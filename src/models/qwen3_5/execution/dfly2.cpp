#include "models/qwen3_5/execution/dfly2.h"

#include "core/device_scope.h"
#include "models/qwen3_5/execution/forward_runtime.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/qwen4_draft_head.h"
#include "models/qwen3_5/execution/tp2/draft_split.h"
#include "core/decode_graph.h"
#include "models/qwen3_5/program/graph_execution.h"
#include "ops/host_moe/host_moe_mailbox.h"

#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/dfly2_draft.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/speculative_round.h"

#include <cmath>
#include <stdexcept>

namespace ninfer::models::qwen3_5::execution {
namespace {

template <class Body>
void each_rank_dfly(const ExecutionContext* ec, int tp_count, Body&& body) {
    if (tp_count == 1) {
        body(0);
        return;
    }
    const ScopedCurrentDevice restore;
    for (int r = 0; r < tp_count; ++r) {
        ScopedCurrentDevice::select(ec->dev[static_cast<std::size_t>(r)]->device);
        body(r);
    }
}

void dfly2_propose_batch(DFly2BatchContext& state, std::int32_t batch, std::uint32_t k) {
    const TpExecution* tp      = state.execution.tp;
    const int tp_count         = tp != nullptr ? 2 : 1;
    const ExecutionContext* ec = tp != nullptr ? tp->execution : nullptr;

    const auto& cfg    = *state.execution.parameters.model.config().dfly2;
    const auto& text   = state.execution.parameters.model.config().text;
    const std::int32_t H = dimension(text.hidden_size);
    const std::int32_t D = dimension(cfg.attention.head_dim);
    const std::int32_t Hq_local  = dimension(cfg.attention.num_attention_heads) / tp_count;
    const std::int32_t Hkv_local = dimension(cfg.attention.num_key_value_heads) / tp_count;
    const std::int32_t bs = dimension(cfg.block_size);
    const std::int32_t rotary_dim =
        static_cast<std::int32_t>(std::lround(static_cast<double>(D) * cfg.partial_rotary_factor));
    const float scale = 1.0F / std::sqrt(static_cast<float>(D));

    ExecutionCore* cores[2] = {&state.execution, state.peer_execution};
    qwen3_5::DFlashDecodeState* frames[2] = {&state.frame, state.peer_frame};
    qwen3_5::PagedKVCache* caches[2]      = {&state.text_cache, state.peer_text_cache};
    Tensor* cont_stores[2] = {&state.continuation_hidden_store, state.peer_continuation_hidden_store};

    Tensor residual[2], anchor_emb[2], positions[2], table_rows[2], frontiers[2];
    each_rank_dfly(ec, tp_count, [&](int r) {
        ExecutionCore& core = *cores[r];
        WorkspaceArena& work = core.work;
        const cudaStream_t stream = core.device.stream;
        const auto& p = *core.parameters.dfly2;
        work.reset();

        Tensor anchors      = frames[r]->anchors.slice(0, 0, batch);
        frontiers[r]        = frames[r]->execution_frontiers.slice(0, 0, batch);
        table_rows[r]       = frames[r]->text_kv_table_rows.slice(0, 0, batch);
        Tensor source_slots = frames[r]->state_source_slots.slice(0, 0, batch);

        anchor_emb[r] = work.alloc(DType::BF16, {H, batch});
        ops::embedding(anchors, core.parameters.text.token_embedding, anchor_emb[r], stream);

        const std::int32_t wide_rows = dimension(text.residual_width());
        Tensor wide_prev = work.alloc(DType::BF16, {wide_rows, batch});
        ops::dfly2_gather_rows(*cont_stores[r], source_slots, wide_prev, stream);
        Tensor prev_hidden = work.alloc(DType::BF16, {H, batch});
        if (core.parameters.qwen4) {
            ops::hyper_connection_mix(wide_prev, core.parameters.qwen4->head.weights,
                                      text.rms_norm_eps, prev_hidden, nullptr, work, stream);
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(prev_hidden.data, static_cast<std::size_t>(H) * 2U,
                                         wide_prev.data, static_cast<std::size_t>(wide_rows) * 2U,
                                         static_cast<std::size_t>(H) * 2U, batch,
                                         cudaMemcpyDeviceToDevice, stream));
        }

        Tensor e_norm = work.alloc(DType::BF16, {H, batch});
        Tensor h_norm = work.alloc(DType::BF16, {H, batch});
        ops::rmsnorm(anchor_emb[r], p.mtp_enorm, cfg.rms_norm_eps, false, e_norm, stream);
        ops::rmsnorm(prev_hidden, p.mtp_hnorm, cfg.rms_norm_eps, false, h_norm, stream);

        Tensor cat = work.alloc(DType::BF16, {2 * H, batch});
        ops::dfly2_concat_last_dim(e_norm, h_norm, cat, stream);

        Tensor fused = work.alloc(DType::BF16, {H, batch});
        project(cat, p.mtp_eh_proj, fused, work, stream);

        residual[r] = work.alloc(DType::BF16, {H, bs, batch});
        ops::dfly2_prepare_slot0(anchor_emb[r], fused, p.mtp_gate, p.mask_embedding, residual[r],
                                 stream);

        positions[r] = work.alloc(DType::I32, {bs, batch});
        ops::dfly2_fill_positions(frontiers[r], bs, positions[r], stream);
    });

    const std::int32_t cols = bs * batch;
    for (std::size_t layer = 0; layer < cfg.num_hidden_layers; ++layer) {
        const std::uint32_t target_layer = cfg.target_kv_layers[layer];
        const std::uint32_t kv_fidx =
            static_cast<std::uint32_t>(text.compact_layer_indices[target_layer]);
        std::array<Tensor, 2> partial_attn, partial_mlp, ar_staging;
        each_rank_dfly(ec, tp_count, [&](int r) {
            ExecutionCore& core = *cores[r];
            WorkspaceArena& work = core.work;
            const cudaStream_t stream = core.device.stream;
            const auto& l = core.parameters.dfly2->layers[layer];

            Tensor ln1 = work.alloc(DType::BF16, {H, cols});
            ops::rmsnorm(residual[r].view({H, cols}), l.input_norm, cfg.rms_norm_eps, false, ln1,
                         stream);

            Tensor q = work.alloc(DType::BF16, {D, Hq_local, bs, batch});
            Tensor g = work.alloc(DType::BF16, {D * Hq_local, cols});
            Tensor k_b = work.alloc(DType::BF16, {D, Hkv_local, bs, batch});
            Tensor v_b = work.alloc(DType::BF16, {D, Hkv_local, bs, batch});
            Tensor qf = q.view({D * Hq_local, cols});
            Tensor kf = k_b.view({D * Hkv_local, cols});
            Tensor vf = v_b.view({D * Hkv_local, cols});
            project(ln1, l.query, qf, work, stream);
            project(ln1, l.gate, g, work, stream);
            project(ln1, l.key, kf, work, stream);
            project(ln1, l.value, vf, work, stream);

            Tensor qn = work.alloc(DType::BF16, {D, Hq_local, bs, batch});
            Tensor kn = work.alloc(DType::BF16, {D, Hkv_local, bs, batch});
            Tensor qn3 = qn.view({D, Hq_local, cols});
            Tensor kn3 = kn.view({D, Hkv_local, cols});
            ops::rmsnorm(q.view({D, Hq_local, cols}), l.query_norm, cfg.rms_norm_eps, false, qn3, stream);
            ops::rmsnorm(k_b.view({D, Hkv_local, cols}), l.key_norm, cfg.rms_norm_eps, false, kn3, stream);

            ops::dfly2_partial_rope(qn, positions[r], rotary_dim, cfg.rope_theta, stream);
            ops::dfly2_partial_rope(kn, positions[r], rotary_dim, cfg.rope_theta, stream);

            Tensor att = work.alloc(DType::BF16, {D, Hq_local, bs, batch});
            const PagedKVBatchLayerView kv_view = caches[r]->batch_layer_view(kv_fidx);
            ops::dfly2_kv_shared_attention(qn, kn, v_b, kv_view, table_rows[r], frontiers[r], bs,
                                           scale, att, stream);
            Tensor att3 = att.view({D, Hq_local, cols});
            ops::sigmoid_mul(g.view({D, Hq_local, cols}), att3, stream);

            partial_attn[r] = work.alloc(DType::BF16, {H, cols});
            ar_staging[r]   = work.alloc(DType::BF16, {H, cols});
            project(att.view({D * Hq_local, cols}), l.output, partial_attn[r], work, stream);
        });
        if (tp_count == 2) {
            ops::allreduce_sum(partial_attn, ar_staging, *ec, *tp->events);
        }
        each_rank_dfly(ec, tp_count, [&](int r) {
            ExecutionCore& core = *cores[r];
            WorkspaceArena& work = core.work;
            const cudaStream_t stream = core.device.stream;
            const auto& l = core.parameters.dfly2->layers[layer];

            Tensor res_flat = residual[r].view({H, cols});
            ops::dfly2_add_residual(res_flat, partial_attn[r], res_flat, stream);

            Tensor ln2 = work.alloc(DType::BF16, {H, cols});
            ops::rmsnorm(res_flat, l.post_attention_norm, cfg.rms_norm_eps, false, ln2, stream);

            const std::int32_t inter_local = dimension(cfg.intermediate_size) / tp_count;
            Tensor gu = work.alloc(DType::BF16, {2 * inter_local, cols});
            Tensor mg = work.alloc(DType::BF16, {inter_local, cols});
            project(ln2, l.mlp.gate_up, gu, work, stream);
            ops::silu_mul(gu.slice(0, 0, inter_local), gu.slice(0, inter_local, inter_local), mg,
                          stream);

            partial_mlp[r] = work.alloc(DType::BF16, {H, cols});
            ar_staging[r]  = work.alloc(DType::BF16, {H, cols});
            project(mg, l.mlp.down, partial_mlp[r], work, stream);
        });
        if (tp_count == 2) {
            ops::allreduce_sum(partial_mlp, ar_staging, *ec, *tp->events);
        }
        each_rank_dfly(ec, tp_count, [&](int r) {
            Tensor res_flat = residual[r].view({H, cols});
            ops::dfly2_add_residual(res_flat, partial_mlp[r], res_flat, cores[r]->device.stream);
        });
    }

    Tensor backbone_h[2], blk_k[2], blk_v[2], prev_tok[2], slot_emb[2], slot_pos[2];
    each_rank_dfly(ec, tp_count, [&](int r) {
        ExecutionCore& core = *cores[r];
        WorkspaceArena& work = core.work;
        const cudaStream_t stream = core.device.stream;
        const auto& p = *core.parameters.dfly2;

        backbone_h[r] = work.alloc(DType::BF16, {H, bs, batch});
        Tensor bh_flat = backbone_h[r].view({H, cols});
        ops::rmsnorm(residual[r].view({H, cols}), p.final_norm, cfg.rms_norm_eps, false, bh_flat, stream);
        blk_k[r]    = work.alloc(DType::BF16, {D, Hkv_local, bs, batch});
        blk_v[r]    = work.alloc(DType::BF16, {D, Hkv_local, bs, batch});
        prev_tok[r] = work.alloc(DType::I32, {batch});
        slot_emb[r] = work.alloc(DType::BF16, {H, batch});
        slot_pos[r] = work.alloc(DType::I32, {batch});
    });

    const std::uint32_t last_kv_fidx =
        static_cast<std::uint32_t>(text.compact_layer_indices[cfg.target_kv_layers.back()]);
    const std::int32_t hcff = dimension(cfg.hidden_correction_intermediate_size);
    const bool use_draft_head = state.execution.qwen4 != nullptr &&
                                state.execution.qwen4->draft_head != nullptr &&
                                state.execution.qwen4->draft_head->split &&
                                state.execution.qwen4->draft_head->peer_token_ids != nullptr;

    Tensor cand_ids[2];
    if (!use_draft_head) {
        each_rank_dfly(ec, tp_count, [&](int r) {
            ExecutionCore& core = *cores[r];
            WorkspaceArena& work = core.work;
            const cudaStream_t stream = core.device.stream;
            const auto& p = *core.parameters.dfly2;
            const std::int32_t v_local = p.output_head.weight.n;
            Tensor bh_draft = work.alloc(DType::BF16, {H, batch * static_cast<std::int32_t>(k)});
            ops::dfly2_slice_slots(backbone_h[r], 1, static_cast<std::int32_t>(k), bh_draft, stream);
            Tensor logits = work.alloc(DType::BF16, {v_local, batch * static_cast<std::int32_t>(k)});
            project(bh_draft, p.output_head, logits, work, stream);
            cand_ids[r] = work.alloc(DType::I32, {64, batch, static_cast<std::int32_t>(k)});
            ops::dfly2_local_top64(logits, cand_ids[r], stream);
        });
    }

    for (std::uint32_t slot = 0; slot <= k; ++slot) {
        std::array<Tensor, 2> h_corr, partial_ac, ac_staging, h_k_arr, mlp_delta_arr;
        each_rank_dfly(ec, tp_count, [&](int r) {
            ExecutionCore& core = *cores[r];
            WorkspaceArena& work = core.work;
            const cudaStream_t stream = core.device.stream;
            const auto& p = *core.parameters.dfly2;

            CUDA_CHECK(cudaMemcpy2DAsync(
                slot_pos[r].data, 4U,
                static_cast<const char*>(positions[r].data) + static_cast<std::size_t>(slot) * 4U,
                static_cast<std::size_t>(bs) * 4U, 4U, batch, cudaMemcpyDeviceToDevice, stream));

            if (slot <= 1) {
                CUDA_CHECK(cudaMemcpyAsync(slot_emb[r].data, anchor_emb[r].data,
                                           anchor_emb[r].bytes(), cudaMemcpyDeviceToDevice, stream));
            } else {
                ops::embedding(prev_tok[r], core.parameters.text.token_embedding, slot_emb[r],
                               stream);
            }

            h_k_arr[r] = work.alloc(DType::BF16, {H, batch});
            CUDA_CHECK(cudaMemcpy2DAsync(
                h_k_arr[r].data, static_cast<std::size_t>(H) * 2U,
                static_cast<const char*>(backbone_h[r].data) + static_cast<std::size_t>(slot) * H * 2U,
                static_cast<std::size_t>(bs) * H * 2U, static_cast<std::size_t>(H) * 2U, batch,
                cudaMemcpyDeviceToDevice, stream));

            Tensor h_n = work.alloc(DType::BF16, {H, batch});
            Tensor e_n = work.alloc(DType::BF16, {H, batch});
            ops::rmsnorm(h_k_arr[r], p.hc_hidden_norm, cfg.rms_norm_eps, false, h_n, stream);
            ops::rmsnorm(slot_emb[r], p.hc_embed_norm, cfg.rms_norm_eps, false, e_n, stream);

            Tensor cat = work.alloc(DType::BF16, {2 * H, batch});
            ops::dfly2_concat_last_dim(h_n, e_n, cat, stream);

            Tensor k_cur = work.alloc(DType::BF16, {D, Hkv_local, 1, batch});
            Tensor k_raw = work.alloc(DType::BF16, {D * Hkv_local, batch});
            Tensor v_cur = work.alloc(DType::BF16, {D * Hkv_local, batch});
            project(cat, p.hca_k_blk_proj, k_raw, work, stream);
            project(cat, p.hca_v_blk_proj, v_cur, work, stream);
            Tensor k_cur3 = k_cur.view({D, Hkv_local, batch});
            ops::rmsnorm(k_raw.view({D, Hkv_local, batch}), p.hca_k_blk_norm, cfg.rms_norm_eps,
                         false, k_cur3, stream);
            ops::dfly2_partial_rope(k_cur, slot_pos[r], rotary_dim, cfg.rope_theta, stream);

            const std::size_t slot_bytes = static_cast<std::size_t>(D) * Hkv_local * 2U;
            const std::size_t dst_pitch  = static_cast<std::size_t>(bs) * slot_bytes;
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<char*>(blk_k[r].data) + slot * slot_bytes, dst_pitch, k_cur.data,
                slot_bytes, slot_bytes, batch, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<char*>(blk_v[r].data) + slot * slot_bytes, dst_pitch, v_cur.data,
                slot_bytes, slot_bytes, batch, cudaMemcpyDeviceToDevice, stream));

            if (slot > 0) {
                Tensor mg = work.alloc(DType::BF16, {hcff, batch});
                Tensor mu = work.alloc(DType::BF16, {hcff, batch});
                project(cat, p.hc_gate_proj, mg, work, stream);
                project(cat, p.hc_up_proj, mu, work, stream);
                ops::silu_mul(mg, mu, mg, stream);
                mlp_delta_arr[r] = work.alloc(DType::BF16, {H, batch});
                project(mg, p.hc_down_proj, mlp_delta_arr[r], work, stream);

                Tensor q_raw = work.alloc(DType::BF16, {D * Hq_local, batch});
                Tensor q_ac  = work.alloc(DType::BF16, {D, Hq_local, 1, batch});
                project(cat, p.hca_q_in, q_raw, work, stream);
                Tensor q_ac3 = q_ac.view({D, Hq_local, batch});
                ops::rmsnorm(q_raw.view({D, Hq_local, batch}), p.hca_q_norm, cfg.rms_norm_eps,
                             false, q_ac3, stream);
                ops::dfly2_partial_rope(q_ac, slot_pos[r], rotary_dim, cfg.rope_theta, stream);

                Tensor ctx_out = work.alloc(DType::BF16, {D, Hq_local, 1, batch});
                const PagedKVBatchLayerView last_kv = caches[r]->batch_layer_view(last_kv_fidx);
                ops::dfly2_kv_shared_attention(q_ac, Tensor{}, Tensor{}, last_kv, table_rows[r],
                                               frontiers[r], 0, scale, ctx_out, stream);

                Tensor bg_in = work.alloc(DType::BF16, {Hq_local, batch});
                project(cat, p.hca_block_gate, bg_in, work, stream);

                Tensor ac_out = work.alloc(DType::BF16, {D, Hq_local, 1, batch});
                ops::dfly2_attentive_correction_blk(
                    q_ac, blk_k[r], blk_v[r], bg_in, p.hca_block_gate_bias, p.hca_block_rel_bias,
                    p.hca_block_sink, ctx_out, static_cast<std::int32_t>(slot), scale, ac_out,
                    stream);

                partial_ac[r] = work.alloc(DType::BF16, {H, batch});
                ac_staging[r] = work.alloc(DType::BF16, {H, batch});
                project(ac_out.view({D * Hq_local, batch}), p.hca_o_proj, partial_ac[r], work,
                        stream);
            }
        });

        if (slot == 0) { continue; }
        if (tp_count == 2) {
            ops::allreduce_sum(partial_ac, ac_staging, *ec, *tp->events);
        }
        each_rank_dfly(ec, tp_count, [&](int r) {
            const cudaStream_t stream = cores[r]->device.stream;
            h_corr[r] = cores[r]->work.alloc(DType::BF16, {H, batch});
            ops::dfly2_add_residual(h_k_arr[r], mlp_delta_arr[r], h_corr[r], stream);
            ops::dfly2_add_residual(h_corr[r], partial_ac[r], h_corr[r], stream);
        });

        if (use_draft_head) {
            Tensor ids0    = cores[0]->work.alloc(DType::I32, {16, batch});
            Tensor scores0 = cores[0]->work.alloc(DType::FP32, {16, batch});
            const Qwen4DraftHead& dh = *state.execution.qwen4->draft_head;
            const ProposalParameters short0{dh.prefix, std::nullopt,
                                            static_cast<std::uint32_t>(dh.rows())};
            const ProposalParameters short1{dh.peer, std::nullopt,
                                            static_cast<std::uint32_t>(dh.rows())};
            dflash2_candidates_split(
                {h_corr[0], h_corr[1]}, {&short0, &short1}, false, ids0, scores0,
                {&cores[0]->work, &cores[1]->work}, *ec, *tp->events);
            const ScopedCurrentDevice restore;
            ScopedCurrentDevice::select(ec->dev[0]->device);
            Tensor ids0_flat = ids0.view({static_cast<std::int32_t>(ids0.numel())});
            ops::proposal_remap_token_ids(ids0_flat, dh.token_ids, dh.rows(),
                                          ec->dev[0]->stream);
            const cudaStream_t s0 = cores[0]->device.stream;
            CUDA_CHECK(cudaMemcpy2DAsync(prev_tok[0].data, 4U, ids0.data, 16U * 4U, 4U, batch,
                                         cudaMemcpyDeviceToDevice, s0));
            Tensor draft_out = frames[0]->draft_tokens.slice(1, 0, batch);
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<char*>(draft_out.data) + static_cast<std::size_t>(slot - 1U) * 4U,
                static_cast<std::size_t>(k) * 4U, ids0.data, 16U * 4U, 4U, batch,
                cudaMemcpyDeviceToDevice, s0));
        } else {
            Tensor best_id[2], best_score[2];
            each_rank_dfly(ec, tp_count, [&](int r) {
                ExecutionCore& core = *cores[r];
                WorkspaceArena& work = core.work;
                const cudaStream_t stream = core.device.stream;
                const auto& p = *core.parameters.dfly2;
                const std::int32_t v_local = p.output_head.weight.n;
                Tensor cand_slot = cand_ids[r].slice(2, static_cast<std::int32_t>(slot - 1U), 1).view({64 * batch});
                Tensor cand_rows = work.alloc(DType::BF16, {H, 64 * batch});
                ops::embedding(cand_slot, p.output_head.weight, cand_rows, stream);
                best_id[r] = work.alloc(DType::I32, {batch});
                best_score[r] = work.alloc(DType::FP32, {batch});
                ops::dfly2_score_candidates(h_corr[r], cand_rows,
                                            cand_slot.view({64, batch}), r * v_local,
                                            best_id[r], best_score[r], stream);
            });
            const cudaStream_t s0 = cores[0]->device.stream;
            if (tp_count == 2) {
                const cudaStream_t s1 = cores[1]->device.stream;
                Tensor peer_id = cores[0]->work.alloc(DType::I32, {batch});
                Tensor peer_sc = cores[0]->work.alloc(DType::FP32, {batch});
                CUDA_CHECK(cudaMemcpyAsync(peer_id.data, best_id[1].data,
                                           static_cast<std::size_t>(batch) * 4U,
                                           cudaMemcpyDeviceToDevice, s1));
                CUDA_CHECK(cudaMemcpyAsync(peer_sc.data, best_score[1].data,
                                           static_cast<std::size_t>(batch) * 4U,
                                           cudaMemcpyDeviceToDevice, s1));
                CUDA_CHECK(cudaEventRecord(tp->events->inputs_ready(1), s1));
                CUDA_CHECK(cudaStreamWaitEvent(s0, tp->events->inputs_ready(1), 0));
                ops::dfly2_pick_best2(best_id[0], best_score[0], peer_id, peer_sc, prev_tok[0], s0);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(prev_tok[0].data, best_id[0].data,
                                           static_cast<std::size_t>(batch) * 4U,
                                           cudaMemcpyDeviceToDevice, s0));
            }
            Tensor draft_out = frames[0]->draft_tokens.slice(1, 0, batch);
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<char*>(draft_out.data) + static_cast<std::size_t>(slot - 1U) * 4U,
                static_cast<std::size_t>(k) * 4U, prev_tok[0].data, 4U, 4U, batch,
                cudaMemcpyDeviceToDevice, s0));
        }
        if (tp_count == 2) {
            const cudaStream_t s0 = cores[0]->device.stream;
            CUDA_CHECK(cudaMemcpyAsync(prev_tok[1].data, prev_tok[0].data,
                                       static_cast<std::size_t>(batch) * 4U,
                                       cudaMemcpyDeviceToDevice, s0));
            CUDA_CHECK(cudaEventRecord(tp->events->inputs_ready(0), s0));
            CUDA_CHECK(cudaStreamWaitEvent(cores[1]->device.stream, tp->events->inputs_ready(0), 0));
        }
    }

    each_rank_dfly(ec, tp_count, [&](int r) { cores[r]->work.reset(); });
}

auto dfly2_decode_batch_body(DFly2BatchContext& state, std::int32_t batch_size, std::uint32_t k,
                             ops::CausalAttentionExecutionEnvelope target_envelope) {
    return [&state, batch_size, k, target_envelope] {
        const TpExecution* tp            = state.execution.tp;
        qwen3_5::DFlashDecodeState& frame = state.frame;
        const cudaStream_t stream        = state.execution.device.stream;

        CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, &state.host_ingress,
                                   sizeof(qwen3_5::DFlashDecodeIngress), cudaMemcpyHostToDevice,
                                   stream));
        if (tp != nullptr) {
            if (state.peer_frame == nullptr || state.peer_continuation_hidden_store == nullptr ||
                tp->replay_records == nullptr) {
                throw std::logic_error("tensor-parallel DFly2 decode requires rank 1's frame");
            }
            const ScopedCurrentDevice scope(tp->execution->dev[1]->device);
            CUDA_CHECK(cudaMemcpyAsync(state.peer_frame->ingress.data, &state.host_ingress,
                                       sizeof(qwen3_5::DFlashDecodeIngress), cudaMemcpyHostToDevice,
                                       tp->execution->dev[1]->stream));
        }

        Tensor anchors          = frame.anchors.slice(0, 0, batch_size);
        Tensor frontiers        = frame.execution_frontiers.slice(0, 0, batch_size);
        Tensor extents          = frame.proposal_extents.slice(0, 0, batch_size);
        Tensor drafts           = frame.draft_tokens.slice(1, 0, batch_size);
        Tensor verify_ids       = frame.verify_ids.slice(1, 0, batch_size);
        Tensor target_positions = frame.verify_positions.slice(1, 0, batch_size);

        std::optional<ops::PeerEvents::StagedScope> staged_draft;
        if (tp != nullptr && tp->staged_draft_collectives) { staged_draft.emplace(*tp->events); }
        dfly2_propose_batch(state, batch_size, k);
        if (tp != nullptr) {
            Tensor peer_drafts = state.peer_frame->draft_tokens.slice(1, 0, batch_size);
            CUDA_CHECK(cudaMemcpyAsync(peer_drafts.data, drafts.data, drafts.bytes(),
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaEventRecord(tp->events->inputs_ready(0), stream));
            const ScopedCurrentDevice scope1(tp->execution->dev[1]->device);
            const cudaStream_t s1 = tp->execution->dev[1]->stream;
            CUDA_CHECK(cudaStreamWaitEvent(s1, tp->events->inputs_ready(0), 0));
            Tensor p_vids = state.peer_frame->verify_ids.slice(1, 0, batch_size);
            Tensor p_vpos = state.peer_frame->verify_positions.slice(1, 0, batch_size);
            ops::speculative_prepare_verify_inputs(
                state.peer_frame->anchors.slice(0, 0, batch_size), peer_drafts,
                state.peer_frame->execution_frontiers.slice(0, 0, batch_size),
                state.peer_frame->proposal_extents.slice(0, 0, batch_size), p_vids, p_vpos, s1);
        }
        staged_draft.reset();

        ops::speculative_prepare_verify_inputs(anchors, drafts, frontiers, extents, verify_ids,
                                               target_positions, stream);
        if (state.execution.qwen4 != nullptr &&
            state.execution.qwen4->dflash_ple_verify_ids != nullptr &&
            state.execution.qwen4->dflash_ple_ready != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(state.execution.qwen4->dflash_ple_verify_ids,
                                       verify_ids.data, verify_ids.bytes(),
                                       cudaMemcpyDeviceToHost, stream));
            ops::host::raise_device_flag(stream, state.execution.qwen4->dflash_ple_ready);
            if (state.start_ple) { state.start_ple(); }
        }

        TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                         {}, state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache, nullptr, tp);
        card.set_forward_runtime(state.execution.qwen4);

        const auto make_view = [&](qwen3_5::DFlashDecodeState& f, const GdnReplayRecords* rr,
                                   bool primary_rank) {
            return TargetVerifyFrameView{
                .ids                     = f.verify_ids.slice(1, 0, batch_size),
                .cache_positions         = f.verify_positions.slice(1, 0, batch_size),
                .rope_positions          = f.target_rope_positions.slice(1, 0, batch_size),
                .valid_columns           = f.target_valid_columns.slice(0, 0, batch_size),
                .kv_table_rows           = f.text_kv_table_rows.slice(0, 0, batch_size),
                .state_source_slots      = f.state_source_slots.slice(0, 0, batch_size),
                .state_destination_slots = f.state_destination_slots.slice(0, 0, batch_size),
                .target_hidden           = f.target_hidden.slice(2, 0, batch_size),
                .target_logits           = f.target_logits.slice(2, 0, batch_size),
                .target_tokens           = f.target_argmax.slice(1, 0, batch_size),
                .drafts                  = f.draft_tokens.slice(1, 0, batch_size),
                .current_extents         = f.proposal_extents.slice(0, 0, batch_size),
                .candidate_ids           = Tensor{},
                .proposal_q              = Tensor{},
                .frontiers               = f.execution_frontiers.slice(0, 0, batch_size),
                .anchors                 = f.anchors.slice(0, 0, batch_size),
                .licensed_tokens         = f.licensed_tokens.slice(1, 0, batch_size),
                .licensed_counts         = f.licensed_counts.slice(0, 0, batch_size),
                .accepted_drafts         = f.accepted_drafts.slice(0, 0, batch_size),
                .selected_hidden         = f.target_continuation_hidden.slice(1, 0, batch_size),
                .replay_records          = rr,
                .sampling                = primary_rank ? f.sampling : nullptr,
                .feature_sink            = nullptr,
            };
        };
        const TargetVerifyFrameView primary = make_view(frame, state.execution.replay_records, true);
        if (tp != nullptr) {
            const TargetVerifyFrameView peer = make_view(*state.peer_frame, tp->replay_records, false);
            target_verify_accept(state.execution, state.continuation_hidden_store, card, primary,
                                 peer, *state.peer_continuation_hidden_store, target_envelope);
        } else {
            target_verify_accept(state.execution, state.continuation_hidden_store, card, primary,
                                 target_envelope);
        }

        CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, frame.egress.data,
                                   sizeof(qwen3_5::DFlashDecodeEgress), cudaMemcpyDeviceToHost,
                                   stream));
    };
}

} // namespace

void dfly2_capture_decode_batch(DFly2BatchContext& state, std::int32_t batch_size, std::uint32_t k,
                                ops::CausalAttentionExecutionEnvelope target_envelope,
                                ninfer::DecodeGraphDefinition& definition) {
    auto body = dfly2_decode_batch_body(state, batch_size, k, target_envelope);
    capture_graph(state, definition, body);
}

void dfly2_decode_batch(DFly2BatchContext& state, std::int32_t batch_size, std::uint32_t k,
                        ops::CausalAttentionExecutionEnvelope target_envelope,
                        ninfer::DecodeGraphExecutable* executable) {
    auto body = dfly2_decode_batch_body(state, batch_size, k, target_envelope);
    run_prepared(state, executable, body);
}

} // namespace ninfer::models::qwen3_5::execution
