// Translation-unit fragment of src/models/qwen3_5/execution/draft.cpp, included once at its end
// (after its closing namespace): the split DFlash2 drafter at tensor-parallel width 2
// (execution/tp2/draft_split.h), sharing draft.cpp's private helpers (the context append, the
// dynamic convolution's prepare, the feature sinks). Not a header.
//
// Rank r holds its 16 of the 32 query heads and 4 of the 8 KV heads of every drafter layer, half of
// the MLP rows and the matching input columns of the attention output and MLP down projections;
// the norms, the dynamic convolution kernels, the feature projection and the token embedding are
// replicated. The residual is replicated and bit-identical on both ranks: the two row-parallel
// projections of a layer write BF16 partials that one allreduce_sum adds (the same combine on both
// ranks), and both ranks then apply the convolution finish to the identical sum.

#include "core/device_scope.h"
#include "models/qwen3_5/execution/tp2/workspace_split.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/tp2/attn_input_proj.h"
#include "ninfer/ops/tp2/dynamic_grouped_conv.h"
#include "ninfer/ops/tp2/rmsnorm_rope.h"
#include "ninfer/ops/tp2/sliding_window_attention.h"
#include "ninfer/ops/speculative_round.h"

namespace ninfer::models::qwen3_5::execution {
namespace {

// Split head counts are derived from DraftConfig (16/4 for 32/8, 8/1 for 16/2).

// Rank r's operands of the split round.
struct DraftRank {
    ExecutionCore* execution;
    DFlashPersistentState* dflash;
    qwen3_5::DFlashDecodeState* frame;
};

std::array<DraftRank, 2> draft_ranks(DFlashBatchContext& state) {
    DFlashPeerDrafter& peer = *state.execution.tp->dflash;
    return {DraftRank{&state.execution, &state.dflash, &state.frame},
            DraftRank{&peer.execution, &peer.dflash, state.peer_frame}};
}

template <class Body>
void each_rank(const ExecutionContext& ec, Body&& body) {
    const ScopedCurrentDevice restore;
    for (int rank = 0; rank < 2; ++rank) {
        ScopedCurrentDevice::select(ec.dev[static_cast<std::size_t>(rank)]->device);
        body(static_cast<std::size_t>(rank));
    }
}

void propose_dflash2_batch_tp2(DFlashBatchContext& state, int batch, int k,
                               DFlashEnvelopes envelopes) {
    const TpExecution& tp      = *state.execution.tp;
    const ExecutionContext& ec = *tp.execution;
    const auto& target         = state.execution.parameters.model.config().text;
    const auto& config         = *state.execution.parameters.model.config().draft;
    const std::int32_t split_q_heads =
        dimension(config.attention.num_attention_heads) / 2;
    const std::int32_t split_kv_heads =
        dimension(config.attention.num_key_value_heads) / 2;
    if (config.rms_norm_eps != 1e-6F || config.rope_theta != 1e7F ||
        config.attention.head_dim != 128 ||
        !((split_q_heads == 16 && split_kv_heads == 4) ||
          (split_q_heads == 8 && split_kv_heads == 1))) {
        throw std::invalid_argument(
            "DFlash2 tp2: the split drafter requires D128 with 32/8 or 16/2 heads");
    }
    const auto ranks           = draft_ranks(state);
    const int width            = k + 1;
    const int columns          = width * batch;
    const int mask_columns     = k * batch;
    const std::int32_t hidden  = dimension(target.hidden_size);
    const std::int32_t q_rows  = split_q_heads * 128;
    const std::int32_t kv_rows = split_kv_heads * 128;
    std::array<Tensor, 2> residual, staging, positions, valid, slots;
    each_rank(ec, [&](std::size_t r) {
        const DraftRank& d        = ranks[r];
        WorkspaceArena& work      = d.execution->work;
        const cudaStream_t stream = d.execution->device.stream;
        work.reset();
        Tensor anchors   = d.frame->anchors.slice(0, 0, batch);
        Tensor frontiers = d.frame->execution_frontiers.slice(0, 0, batch);
        valid[r]         = d.frame->proposal_valid_columns.slice(0, 0, batch);
        slots[r]         = d.frame->state_destination_slots.slice(0, 0, batch);
        Tensor ids       = d.frame->proposal_ids.slice(1, 0, batch);
        positions[r]     = d.frame->proposal_positions.slice(1, 0, batch);
        ops::prepare_masked_block(anchors, frontiers, valid[r], dimension(config.mask_token_id),
                                  ids, positions[r], stream);
        residual[r] = work.alloc(DType::BF16, {hidden, width, batch});
        staging[r]  = work.alloc(DType::BF16, {hidden, width, batch});
        Tensor flat = residual[r].view({hidden, columns});
        ops::embedding(ids.view({columns}), d.execution->parameters.text.token_embedding, flat,
                       stream);
    });
    const auto layer_of = [&](std::size_t r, std::size_t layer) -> const DraftBlockParameters& {
        return ranks[r].execution->parameters.draft->layers[layer];
    };
    const std::size_t layer_count = state.execution.parameters.draft->layers.size();
    for (std::size_t layer = 0; layer < layer_count; ++layer) {
        nvtx::ScopedRange layer_range(nvtx::Name::DFlashLayer, nvtx::Category::DFlash, layer);
        {
            auto scope0 = ranks[0].execution->work.scope();
            auto scope1 = ranks[1].execution->work.scope();
            std::array<workspace::DFlash2BranchRoots, 2> branch;
            std::array<Tensor, 2> partial;
            each_rank(ec, [&](std::size_t r) {
                ExecutionCore& core       = *ranks[r].execution;
                WorkspaceArena& work      = core.work;
                const cudaStream_t stream = core.device.stream;
                const auto& p             = layer_of(r, layer);
                branch[r] = workspace::dflash2_branch(work, target, config, width, batch);
                prepare_dynamic_branch(core, residual[r], p.input_norm, config.rms_norm_eps,
                                       *p.attention_conv, branch[r]);
                Tensor query      = work.alloc(DType::BF16, {128, split_q_heads, width, batch});
                Tensor key        = work.alloc(DType::BF16, {128, split_kv_heads, width, batch});
                Tensor value      = work.alloc(DType::BF16, {128, split_kv_heads, width, batch});
                Tensor query_flat = query.view({q_rows, columns});
                Tensor key_flat   = key.view({kv_rows, columns});
                Tensor value_flat = value.view({kv_rows, columns});
                if (hidden == 5120) {
                    ops::attn_input_proj_head_block(branch[r].prepared.view({hidden, columns}),
                                                    p.query_key_value.weight, query_flat, key_flat,
                                                    value_flat, stream);
                } else {
                    Tensor qkv = work.alloc(DType::BF16, {q_rows + 2 * kv_rows, columns});
                    project(branch[r].prepared.view({hidden, columns}), p.query_key_value, qkv, work,
                            stream);
                    const std::size_t col_stride = static_cast<std::size_t>(q_rows + 2 * kv_rows) * 2U;
                    CUDA_CHECK(cudaMemcpy2DAsync(query_flat.data, static_cast<std::size_t>(q_rows) * 2U,
                                                 qkv.data, col_stride, static_cast<std::size_t>(q_rows) * 2U,
                                                 static_cast<std::size_t>(columns), cudaMemcpyDeviceToDevice,
                                                 stream));
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        key_flat.data, static_cast<std::size_t>(kv_rows) * 2U,
                        static_cast<const std::byte*>(qkv.data) + static_cast<std::size_t>(q_rows) * 2U,
                        col_stride, static_cast<std::size_t>(kv_rows) * 2U,
                        static_cast<std::size_t>(columns), cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        value_flat.data, static_cast<std::size_t>(kv_rows) * 2U,
                        static_cast<const std::byte*>(qkv.data) +
                            static_cast<std::size_t>(q_rows + kv_rows) * 2U,
                        col_stride, static_cast<std::size_t>(kv_rows) * 2U,
                        static_cast<std::size_t>(columns), cudaMemcpyDeviceToDevice, stream));
                }
                ops::rmsnorm_rope_head_block(positions[r], p.query_norm, p.key_norm, query, key,
                                             stream);
                Tensor attention = work.alloc(DType::BF16, {128, split_q_heads, width, batch});
                ops::sliding_window_attention_head_block(
                    query, key, value, positions[r], valid[r], slots[r],
                    {128, split_q_heads, split_kv_heads}, dimension(config.sliding_window),
                    static_cast<float>(1.0 / std::sqrt(double(config.attention.head_dim))),
                    ranks[r].dflash->local_layer(static_cast<std::uint32_t>(layer)),
                    envelopes.local, work, attention, stream);
                partial[r]       = work.alloc(DType::BF16, {hidden, width, batch});
                Tensor projected = partial[r].view({hidden, columns});
                project(attention.view({q_rows, columns}), p.output, projected, work, stream);
            });
            ops::allreduce_sum(partial, staging, ec, *tp.events);
            each_rank(ec, [&](std::size_t r) {
                Tensor target_residual = residual[r];
                const cudaStream_t stream = ranks[r].execution->device.stream;
                if (hidden != 5120) {
                    for (int b = 0; b < batch; ++b) {
                        Tensor z_b = partial[r].slice(2, b, 1).view({hidden, width});
                        Tensor c_b = branch[r].finish_delta.slice(2, b, 1).view(
                            {branch[r].finish_delta.ne[0], width});
                        Tensor r_b = target_residual.slice(2, b, 1).view({hidden, width});
                        ops::dynamic_conv_output_add(
                            z_b, c_b, layer_of(r, layer).attention_conv->base_kernel, r_b, stream);
                    }
                } else {
                    ops::dynamic_grouped_conv_finish_add(
                        partial[r], layer_of(r, layer).attention_conv->base_kernel,
                        branch[r].finish_delta, target_residual, stream);
                }
            });
        }
        {
            auto scope0 = ranks[0].execution->work.scope();
            auto scope1 = ranks[1].execution->work.scope();
            std::array<workspace::DFlash2BranchRoots, 2> branch;
            std::array<Tensor, 2> partial;
            each_rank(ec, [&](std::size_t r) {
                ExecutionCore& core       = *ranks[r].execution;
                WorkspaceArena& work      = core.work;
                const cudaStream_t stream = core.device.stream;
                const auto& p             = layer_of(r, layer);
                branch[r] = workspace::dflash2_branch(work, target, config, width, batch);
                prepare_dynamic_branch(core, residual[r], p.post_attention_norm,
                                       config.rms_norm_eps, *p.mlp_conv, branch[r]);
                const std::int32_t gate_up = p.mlp.gate_up.weight.n;
                const std::int32_t half    = gate_up / 2;
                Tensor activation;
                if (dflash2_split_mlp_fused(p.mlp.gate_up)) {
                    activation = work.alloc(DType::BF16, {half, columns});
                    project_swiglu(branch[r].prepared.view({hidden, columns}), p.mlp.gate_up,
                                   activation, work, stream);
                } else {
                    Tensor gu = work.alloc(DType::BF16, {gate_up, columns});
                    project(branch[r].prepared.view({hidden, columns}), p.mlp.gate_up, gu, work,
                            stream);
                    activation = work.alloc(DType::BF16, {half, columns});
                    ops::silu_mul(gu.slice(0, 0, half), gu.slice(0, half, half), activation,
                                  stream);
                }
                partial[r]       = work.alloc(DType::BF16, {hidden, width, batch});
                Tensor projected = partial[r].view({hidden, columns});
                project(activation, p.mlp.down, projected, work, stream);
            });
            ops::allreduce_sum(partial, staging, ec, *tp.events);
            each_rank(ec, [&](std::size_t r) {
                Tensor target_residual = residual[r];
                const cudaStream_t stream = ranks[r].execution->device.stream;
                if (hidden != 5120) {
                    for (int b = 0; b < batch; ++b) {
                        Tensor z_b = partial[r].slice(2, b, 1).view({hidden, width});
                        Tensor c_b = branch[r].finish_delta.slice(2, b, 1).view(
                            {branch[r].finish_delta.ne[0], width});
                        Tensor r_b = target_residual.slice(2, b, 1).view({hidden, width});
                        ops::dynamic_conv_output_add(
                            z_b, c_b, layer_of(r, layer).mlp_conv->base_kernel, r_b, stream);
                    }
                } else {
                    ops::dynamic_grouped_conv_finish_add(
                        partial[r], layer_of(r, layer).mlp_conv->base_kernel, branch[r].finish_delta,
                        target_residual, stream);
                }
            });
        }
    }
    std::array<Tensor, 2> final_hidden;
    each_rank(ec, [&](std::size_t r) {
        ExecutionCore& core = *ranks[r].execution;
        final_hidden[r]     = core.work.alloc(DType::BF16, {hidden, mask_columns});
        if (hidden == 5120) {
            ops::rmsnorm_pack_tail(residual[r], core.parameters.draft->final_norm, final_hidden[r],
                                   core.device.stream);
        } else {
            for (int b = 0; b < batch; ++b) {
                Tensor src_b = residual[r].slice(2, b, 1).slice(1, 1, k).view({hidden, k});
                Tensor dst_b = final_hidden[r].slice(1, b * k, k);
                ops::rmsnorm(src_b, core.parameters.draft->final_norm, config.rms_norm_eps, false,
                             dst_b, core.device.stream);
            }
        }
    });

    // Candidates: both ranks rank their head blocks. The rank that holds the candidate selector
    // (dflash2_selector_rank) selects into its frame; with the selector on rank 1 both ranks merge
    // the candidates, since acceptance on rank 0 reads them.
    const std::size_t selecting     = dflash2_selector_rank(state.execution.parameters);
    const ProposalParameters& head0 = *state.execution.parameters.proposal;
    if (selecting == 1 && (!head0.split() || ranks[1].frame->candidate_ids.data == nullptr ||
                           ranks[1].frame->proposal_q.data == nullptr)) {
        throw std::logic_error(
            "DFlash2 tp2: a candidate selector on rank 1 needs the split head and rank 1's "
            "candidate and proposal buffers");
    }
    const std::int32_t top_k = dimension(config.dflash2.selector_top_k);
    std::array<Tensor, 2> candidates;
    std::array<Tensor, 2> ids;
    std::array<Tensor, 2> scores;
    for (std::size_t r = 0; r < 2; ++r) {
        candidates[r] = ranks[r].frame->candidate_ids.slice(2, 0, batch);
        ids[r]        = candidates[r].view({top_k, mask_columns});
    }
    scores[0] = state.execution.work.alloc(DType::FP32, {top_k, mask_columns});
    if (selecting == 1) {
        scores[1] = ranks[1].execution->work.alloc(DType::FP32, {top_k, mask_columns});
    }
    if (state.execution.qwen4 != nullptr && state.execution.qwen4->draft_head != nullptr &&
        state.execution.qwen4->draft_head->split &&
        state.execution.qwen4->draft_head->peer_token_ids != nullptr) {
        const Qwen4DraftHead& dh = *state.execution.qwen4->draft_head;
        const ProposalParameters short0{dh.prefix, std::nullopt, 0};
        const ProposalParameters short1{dh.peer, std::nullopt, dh.prefix_rows};
        dflash2_candidates_split(
            final_hidden, {&short0, &short1}, false, ids[0], scores[0],
            {&state.execution.work, &ranks[1].execution->work}, ec, *tp.events,
            selecting == 1 ? &ids[1] : nullptr, selecting == 1 ? &scores[1] : nullptr);
        {
            const ScopedCurrentDevice restore;
            ScopedCurrentDevice::select(ec.dev[0]->device);
            Tensor ids0_flat = ids[0].view({ids[0].numel()});
            ops::proposal_remap_token_ids(ids0_flat, dh.token_ids, dh.rows(), ec.dev[0]->stream);
            if (selecting == 1) {
                ScopedCurrentDevice::select(ec.dev[1]->device);
                Tensor ids1_flat = ids[1].view({ids[1].numel()});
                ops::proposal_remap_token_ids(ids1_flat, dh.peer_token_ids, dh.rows(),
                                              ec.dev[1]->stream);
            }
        }
    } else if (head0.split()) {
        dflash2_candidates_split(
            final_hidden, {&head0, &*ranks[1].execution->parameters.proposal}, false, ids[0],
            scores[0], {&state.execution.work, &ranks[1].execution->work}, ec, *tp.events,
            selecting == 1 ? &ids[1] : nullptr, selecting == 1 ? &scores[1] : nullptr);
    } else {
        const ScopedCurrentDevice rank0(ec.dev[0]->device);
        const cudaStream_t stream = state.execution.device.stream;
        if (head0.token_ids) {
            ops::linear_topk(final_hidden[0], head0.head.weight, *head0.token_ids, ids[0],
                             scores[0], state.execution.work, stream);
        } else {
            ops::linear_topk(
                final_hidden[0], head0.head.weight,
                dimension(state.execution.parameters.model.resources().public_token_count), ids[0],
                scores[0], state.execution.work, stream);
        }
    }
    {
        const ScopedCurrentDevice owner(ec.dev[selecting]->device);
        ExecutionCore& core                = *ranks[selecting].execution;
        qwen3_5::DFlashDecodeState& frame  = *ranks[selecting].frame;
        const SelectorParameters& selector = *core.parameters.draft->selector;
        auto& work                         = core.work;
        const cudaStream_t stream          = core.device.stream;
        Tensor projected =
            work.alloc(DType::BF16, {dimension(config.dflash2.selector_rank), mask_columns});
        project(final_hidden[selecting], selector.hidden_projection, projected, work, stream);
        Tensor drafts     = frame.draft_tokens.slice(1, 0, batch);
        Tensor proposal_q = frame.proposal_q.slice(2, 0, batch);
        ops::candidate_selector_path(
            candidates[selecting], scores[selecting].view({top_k, k, batch}),
            projected.view({dimension(config.dflash2.selector_rank), k, batch}),
            frame.anchors.slice(0, 0, batch), selector.predecessor_codebook,
            selector.successor_codebook, frame.execution_frontiers.slice(0, 0, batch),
            frame.sampling, drafts, proposal_q, work, stream);
    }
    state.execution.work.reset();
    ranks[1].execution->work.reset();
}

} // namespace

bool dflash2_drafter_split(const Parameters& parameters) {
    if (!parameters.draft || parameters.draft->layers.empty()) { return false; }
    const auto& draft = parameters.model.config().draft;
    return draft && parameters.draft->layers.front().context_key.weight.n <
                        static_cast<std::int32_t>(draft->attention.key_width());
}

std::size_t dflash2_selector_rank(const Parameters& rank0) {
    return rank0.draft && rank0.draft->selector ? 0U : 1U;
}

void dflash2_share_drafts_tp2(DFlashBatchContext& state, std::int32_t batch_size) {
    const TpExecution* tp = state.execution.tp;
    if (tp == nullptr || state.peer_frame == nullptr) {
        throw std::logic_error("DFlash2 tp2 drafts need rank 1's frame");
    }
    const ExecutionContext& ec       = *tp->execution;
    const ops::PeerEvents& events    = *tp->events;
    qwen3_5::DFlashDecodeState& peer = *state.peer_frame;
    const std::array<qwen3_5::DFlashDecodeState*, 2> frames{&state.frame, &peer};
    // The selecting rank's drafts (with a selector on rank 1 also their distributions, which rank
    // 0's acceptance reads) reach the other rank through one pull each, ordered after the proposal
    // by a cross-device event, as the collectives' transfers are; nothing writes them again this
    // round.
    const bool from_peer =
        tp->dflash != nullptr && dflash2_selector_rank(state.execution.parameters) == 1;
    const std::size_t source = from_peer ? 1U : 0U;
    const std::size_t target = 1U - source;
    const ScopedCurrentDevice restore;
    ScopedCurrentDevice::select(ec.dev[source]->device);
    CUDA_CHECK(
        cudaEventRecord(events.inputs_ready(static_cast<int>(source)), ec.dev[source]->stream));
    ScopedCurrentDevice::select(ec.dev[target]->device);
    const cudaStream_t stream = ec.dev[target]->stream;
    CUDA_CHECK(cudaStreamWaitEvent(stream, events.inputs_ready(static_cast<int>(source)), 0));
    const auto pull = [&](const Tensor& to, const Tensor& from) {
        CUDA_CHECK(::ninfer::memcpy_device_async(to.data, from.data, from.bytes(), stream));
    };
    pull(frames[target]->draft_tokens.slice(1, 0, batch_size),
         frames[source]->draft_tokens.slice(1, 0, batch_size));
    if (from_peer) {
        if (state.frame.proposal_q.data == nullptr || peer.proposal_q.data == nullptr) {
            throw std::logic_error("DFlash2 tp2: a selector on rank 1 needs proposal_q on both "
                                   "ranks");
        }
        pull(state.frame.proposal_q.slice(2, 0, batch_size),
             peer.proposal_q.slice(2, 0, batch_size));
    }
    // The round continues into the target forward's captured mailbox exchanges, and a rank that
    // reaches its first exchange spins on the peer. Under WSL2 the peer's outstanding pull from
    // this device stalls behind that spin, so the target's inbound copies must be
    // complete before either rank enters the mailbox phase: the rendezvous the MTP path gets from
    // its draft phase's staged collectives.
    // Only once the draft phase runs on the staged copies (the WSL2 step-down): where the mailbox
    // holds, the extra cross-stream wait is not needed and the decode round stays as it was.
    if (tp->staged_draft_collectives) {
        CUDA_CHECK(cudaEventRecord(events.pull_done(static_cast<int>(target)), stream));
        ScopedCurrentDevice::select(ec.dev[source]->device);
        CUDA_CHECK(cudaStreamWaitEvent(ec.dev[source]->stream,
                                       events.pull_done(static_cast<int>(target)), 0));
    }
    // Rank 1 derives its verification inputs from its drafts with the same Op as rank 0.
    ScopedCurrentDevice::select(ec.dev[1]->device);
    Tensor verify_ids = peer.verify_ids.slice(1, 0, batch_size);
    Tensor positions  = peer.verify_positions.slice(1, 0, batch_size);
    ops::speculative_prepare_verify_inputs(
        peer.anchors.slice(0, 0, batch_size), peer.draft_tokens.slice(1, 0, batch_size),
        peer.execution_frontiers.slice(0, 0, batch_size),
        peer.proposal_extents.slice(0, 0, batch_size), verify_ids, positions, ec.dev[1]->stream);
}

void dflash2_draft_round_tp2(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                             DFlashEnvelopes envelopes) {
    const TpExecution* tp = state.execution.tp;
    if (tp == nullptr || tp->dflash == nullptr || state.peer_frame == nullptr) {
        throw std::logic_error("DFlash2 tp2 round requires the split drafter on both ranks");
    }
    const auto ranks = draft_ranks(state);
    each_rank(*tp->execution, [&](std::size_t r) {
        const DraftRank& d        = ranks[r];
        ExecutionCore& core       = *d.execution;
        const cudaStream_t stream = core.device.stream;
        core.work.reset();
        Tensor active_lanes   = d.frame->active_lanes.slice(0, 0, batch_size);
        Tensor context_starts = d.frame->context_frontiers.slice(0, 0, batch_size);
        Tensor frontiers      = d.frame->execution_frontiers.slice(0, 0, batch_size);
        Tensor positions      = d.frame->append_positions.slice(1, 0, batch_size);
        Tensor counts         = d.frame->append_counts.slice(0, 0, batch_size);
        Tensor destinations   = d.frame->state_destination_slots.slice(0, 0, batch_size);
        // At the frame's full window: a row's pending features may come from a wider round.
        Tensor compact = core.work.alloc(
            DType::BF16, {dimension(core.parameters.draft->feature_projection.weight.k),
                          d.frame->append_positions.ne[0], batch_size});
        ops::prepare_ragged_prefix(d.dflash->pending_features, active_lanes, context_starts,
                                   frontiers, compact, positions, counts, stream);
        DFlashAppendContext append{core, *d.dflash};
        append_context_impl(append, compact, positions, counts, destinations, envelopes.append);
    });
    nvtx::ScopedRange proposal_range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash,
                                     static_cast<std::uint64_t>(k + 1U) * batch_size);
    propose_dflash2_batch_tp2(state, batch_size, static_cast<int>(k), envelopes);
}

void dflash_append_context_peer(DFlashPeerDrafter& peer, const qwen3_5::DFlashDecodeIngress& host,
                                std::int32_t batch, std::uint32_t draft_window,
                                ops::ContextKVMaterializeExecutionEnvelope envelope) {
    ExecutionCore& core = peer.execution;
    if (!core.io.dflash_decode) {
        throw std::logic_error("DFlash2 tp2: rank 1 has no DFlash decode frame");
    }
    const ScopedCurrentDevice rank1(core.device.device);
    qwen3_5::DFlashDecodeState& frame = *core.io.dflash_decode;
    const cudaStream_t stream         = core.device.stream;
    CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, &host, sizeof(qwen3_5::DFlashDecodeIngress),
                               cudaMemcpyHostToDevice, stream));
    core.work.reset();
    Tensor features =
        core.work.alloc(DType::BF16, {dimension(core.parameters.draft->feature_projection.weight.k),
                                      static_cast<std::int32_t>(draft_window + 1U), batch});
    Tensor positions = frame.append_positions.slice(1, 0, batch);
    Tensor counts    = frame.append_counts.slice(0, 0, batch);
    ops::prepare_ragged_prefix(peer.dflash.pending_features, frame.active_lanes.slice(0, 0, batch),
                               frame.context_frontiers.slice(0, 0, batch),
                               frame.execution_frontiers.slice(0, 0, batch), features, positions,
                               counts, stream);
    DFlashAppendContext append{core, peer.dflash};
    append_context_impl(append, features, positions, counts,
                        frame.state_destination_slots.slice(0, 0, batch), envelope);
}

DFlashFeatureSink dflash_peer_batch_sink(DFlashPeerDrafter& peer, const Tensor& lanes,
                                         const Tensor& valid_columns, std::int32_t width,
                                         std::int32_t batch) {
    const auto& config = *peer.execution.parameters.model.config().draft;
    return DFlashFeatureSink{
        .batch_features      = &peer.dflash.pending_features,
        .batch_lanes         = &lanes,
        .batch_valid_columns = &valid_columns,
        .batch_width         = width,
        .batch_size          = batch,
        .layers              = std::span<const std::uint32_t>(config.target_layer_ids),
    };
}

DFlashFeatureSink dflash_peer_prefill_sink(DFlashPeerDrafter& peer,
                                           qwen3_5::DFlashPrefillIngress* host_ingress) {
    const auto& config = *peer.execution.parameters.model.config().draft;
    return DFlashFeatureSink{
        .features  = &peer.dflash.prefill_features,
        .positions = &peer.dflash.prefill_positions,
        .layers    = std::span<const std::uint32_t>(config.target_layer_ids),
        .consume_prefill =
            [&peer, host_ingress](const Tensor& features, const Tensor& positions, bool) {
                ExecutionCore& core = peer.execution;
                if (!core.io.dflash_prefill || host_ingress == nullptr) {
                    throw std::logic_error("DFlash2 tp2: rank 1 prefill controls are unavailable");
                }
                auto& frame = *core.io.dflash_prefill;
                // Rank 0's consumer filled the host record with this chunk's bindings.
                CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, host_ingress,
                                           sizeof(qwen3_5::DFlashPrefillIngress),
                                           cudaMemcpyHostToDevice, core.device.stream));
                const auto exact = static_cast<std::uint32_t>(features.ne[1]);
                DFlashAppendContext append{core, peer.dflash};
                append_context_impl(append, features, positions, frame.append_count,
                                    frame.state_destination_slot, {exact, exact});
            },
    };
}

} // namespace ninfer::models::qwen3_5::execution
