#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

void dfly2_prepare_slot0(const Tensor& anchor_emb, const Tensor& mtp_fused, const Tensor& mtp_gate,
                         const Tensor& mask_emb, Tensor& out_block, cudaStream_t stream);

void dfly2_partial_rope(Tensor& x, const Tensor& positions, std::int32_t rotary_dim,
                        float rope_theta, cudaStream_t stream);

void dfly2_kv_shared_attention(const Tensor& q, const Tensor& k_blk, const Tensor& v_blk,
                               const PagedKVBatchLayerView& kv_cache, const Tensor& table_rows,
                               const Tensor& anchor_pos, std::int32_t valid_blk_len, float scale,
                               Tensor& out, cudaStream_t stream);

void dfly2_attentive_correction_blk(const Tensor& q, const Tensor& k_blk, const Tensor& v_blk,
                                    const Tensor& block_gate_in, const Tensor& block_gate_bias,
                                    const Tensor& block_rel_bias, const Tensor& block_sink,
                                    const Tensor& ctx_out, std::int32_t slot_idx, float scale,
                                    Tensor& out, cudaStream_t stream);

void dfly2_concat_last_dim(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream);

void dfly2_add_residual(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream);

void dfly2_fill_positions(const Tensor& frontiers, std::int32_t stride, Tensor& out, cudaStream_t stream);

void dfly2_gather_rows(const Tensor& table, const Tensor& indices, Tensor& out, cudaStream_t stream);

void dfly2_slice_slots(const Tensor& src, std::int32_t start_slot, std::int32_t num_slots,
                       Tensor& dst, cudaStream_t stream);

void dfly2_local_top64(const Tensor& logits, Tensor& out_ids, cudaStream_t stream);

void dfly2_score_candidates(const Tensor& h, const Tensor& cand_rows, const Tensor& cand_ids,
                            std::int32_t id_offset, Tensor& best_id, Tensor& best_score,
                            cudaStream_t stream);

void dfly2_pick_best2(const Tensor& id0, const Tensor& score0, const Tensor& id1,
                      const Tensor& score1, Tensor& out_id, cudaStream_t stream);

} // namespace ninfer::ops