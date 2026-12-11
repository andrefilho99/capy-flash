#include "ninfer/ops/dfly2_draft.h"

#include "core/device.h"
#include "core/paged_kv_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }

__global__ void prepare_slot0_kernel(const __nv_bfloat16* anchor_emb,
                                     const __nv_bfloat16* mtp_fused,
                                     const __nv_bfloat16* mtp_gate,
                                     const __nv_bfloat16* mask_emb,
                                     __nv_bfloat16* out_block,
                                     std::int32_t H, std::int32_t block_size, std::int32_t B) {
    const std::int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::int32_t total = H * block_size * B;
    if (idx >= total) { return; }
    const std::int32_t h = idx % H;
    const std::int32_t sb = idx / H;
    const std::int32_t slot = sb % block_size;
    const std::int32_t b = sb / block_size;
    if (slot == 0) {
        const std::int32_t bh = b * H + h;
        const float v = bf16_to_f32(anchor_emb[bh]) +
                        bf16_to_f32(mtp_fused[bh]) * bf16_to_f32(mtp_gate[h]);
        out_block[idx] = f32_to_bf16(v);
    } else {
        out_block[idx] = mask_emb[h];
    }
}

__global__ void partial_rope_kernel(__nv_bfloat16* x, const std::int32_t* positions,
                                    std::int32_t D, std::int32_t H, std::int32_t L, std::int32_t B,
                                    std::int32_t rotary_dim, float rope_theta) {
    const std::int32_t half = rotary_dim / 2;
    const std::int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::int32_t total = half * H * L * B;
    if (idx >= total) { return; }
    const std::int32_t d = idx % half;
    const std::int32_t rem = idx / half;
    const std::int32_t h = rem % H;
    const std::int32_t lb = rem / H;
    const std::int32_t pos = positions[lb];

    const float inv_freq =
        1.0F / powf(rope_theta, static_cast<float>(2 * d) / static_cast<float>(rotary_dim));
    const float angle = static_cast<float>(pos) * inv_freq;
    const float c = cosf(angle);
    const float s = sinf(angle);

    const std::int64_t base = (static_cast<std::int64_t>(lb) * H + h) * D;
    const float x0 = bf16_to_f32(x[base + d]);
    const float x1 = bf16_to_f32(x[base + d + half]);
    x[base + d]        = f32_to_bf16(x0 * c - x1 * s);
    x[base + d + half] = f32_to_bf16(x1 * c + x0 * s);
}

__device__ __forceinline__ void hadamard256_warp(float (&q)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = q[i], b = q[i + 1];
        q[i] = a + b; q[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const float a = q[i + j], b = q[i + j + 2];
            q[i + j] = a + b; q[i + j + 2] = a - b;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = q[j], b = q[j + 4];
        q[j] = a + b; q[j + 4] = a - b;
    }
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        const bool upper = (lane & stride) != 0;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float peer = __shfl_xor_sync(0xffffffffu, q[c], stride);
            q[c] = upper ? (peer - q[c]) : (q[c] + peer);
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) { q[c] *= 0.0625F; }
}

template <int D>
__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem, int tid) {
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    if ((tid & 31) == 0) { smem[tid >> 5] = val; }
    __syncthreads();
    float total = 0.0F;
    if (tid < 8) { total = smem[tid]; }
    if (tid < 32) {
        total += __shfl_xor_sync(0xffffffffu, total, 4);
        total += __shfl_xor_sync(0xffffffffu, total, 2);
        total += __shfl_xor_sync(0xffffffffu, total, 1);
        if (tid == 0) { smem[0] = total; }
    }
    __syncthreads();
    return smem[0];
}

template <bool IsInt8>
__global__ void kv_shared_attention_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const __half* __restrict__ k_scale_pages,
    const __half* __restrict__ v_scale_pages,
    const std::int32_t* __restrict__ block_tables,
    std::int32_t table_stride,
    const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ anchor_pos,
    std::int32_t Hq, std::int32_t Hkv, std::int32_t L, std::int32_t valid_blk_len,
    float scale, __nv_bfloat16* __restrict__ out) {
    constexpr int D = 256;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d_base = lane * 8;

    const int slot = blockIdx.x % L;
    const int rem  = blockIdx.x / L;
    const int hq   = rem % Hq;
    const int b    = rem / Hq;
    const int hkv  = hq / (Hq / Hkv);

    const std::int64_t q_off = ((static_cast<std::int64_t>(b) * L + slot) * Hq + hq) * D;
    float q_raw[8];
    {
        const uint4 qv = *reinterpret_cast<const uint4*>(&q[q_off + d_base]);
        const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qv);
#pragma unroll
        for (int c = 0; c < 8; ++c) { q_raw[c] = bf16_to_f32(qb[c]); }
    }
    float q_rot[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) { q_rot[c] = q_raw[c]; }
    if constexpr (IsInt8) { hadamard256_warp(q_rot, lane); }

    float m = -1e30F;
    float l = 0.0F;
    float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

    const std::int32_t ctx_len = anchor_pos[b];
    const std::int32_t* tbl = block_tables + static_cast<std::int64_t>(table_rows[b]) * table_stride;
    const std::int32_t num_pages = (ctx_len + kPagedKVPageSize - 1) / kPagedKVPageSize;

    for (std::int32_t p_idx = warp_id; p_idx < num_pages; p_idx += 8) {
        const std::int32_t phys_page = tbl[p_idx];
        const std::int32_t tok_end =
            min(kPagedKVPageSize, ctx_len - p_idx * kPagedKVPageSize);
        const std::int64_t page_base =
            (static_cast<std::int64_t>(phys_page) * Hkv + hkv) * kPagedKVPageSize;

        for (std::int32_t t = 0; t < tok_end; ++t) {
            const std::int64_t row = page_base + t;
            float k_f[8];
            float v_f[8];
            if constexpr (IsInt8) {
                const auto* kp = static_cast<const std::int8_t*>(k_pages);
                const auto* vp = static_cast<const std::int8_t*>(v_pages);
                const int g = lane >> 3;
                const float ks = __half2float(k_scale_pages[row * 4 + g]);
                const float vs = __half2float(v_scale_pages[row * 4 + g]);
                const int2 kv = *reinterpret_cast<const int2*>(&kp[row * D + d_base]);
                const int2 vv = *reinterpret_cast<const int2*>(&vp[row * D + d_base]);
                const std::int8_t* kb = reinterpret_cast<const std::int8_t*>(&kv);
                const std::int8_t* vb = reinterpret_cast<const std::int8_t*>(&vv);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    k_f[c] = static_cast<float>(kb[c]) * ks;
                    v_f[c] = static_cast<float>(vb[c]) * vs;
                }
            } else {
                const auto* kp = static_cast<const __nv_bfloat16*>(k_pages);
                const auto* vp = static_cast<const __half*>(v_pages);
                const uint4 kv = *reinterpret_cast<const uint4*>(&kp[row * D + d_base]);
                const uint4 vv = *reinterpret_cast<const uint4*>(&vp[row * D + d_base]);
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
                const __half* vb = reinterpret_cast<const __half*>(&vv);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    k_f[c] = bf16_to_f32(kb[c]);
                    v_f[c] = __half2float(vb[c]);
                }
            }
            float psum = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) { psum += q_rot[c] * k_f[c]; }
            psum += __shfl_xor_sync(0xffffffffu, psum, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 8);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            const float dot = psum * scale;
            const float m_new = fmaxf(m, dot);
            const float exp_m = expf(m - m_new);
            const float exp_d = expf(dot - m_new);
            l = l * exp_m + exp_d;
#pragma unroll
            for (int c = 0; c < 8; ++c) { acc[c] = acc[c] * exp_m + exp_d * v_f[c]; }
            m = m_new;
        }
    }

    if (k_blk != nullptr && v_blk != nullptr && warp_id == 0) {
        for (std::int32_t t = 0; t < valid_blk_len; ++t) {
            const std::int64_t kv_off =
                ((static_cast<std::int64_t>(b) * L + t) * Hkv + hkv) * D + d_base;
            const uint4 kv = *reinterpret_cast<const uint4*>(&k_blk[kv_off]);
            const uint4 vv = *reinterpret_cast<const uint4*>(&v_blk[kv_off]);
            const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv);
            float psum = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) { psum += q_raw[c] * bf16_to_f32(kb[c]); }
            psum += __shfl_xor_sync(0xffffffffu, psum, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 8);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            const float dot = psum * scale;
            const float m_new = fmaxf(m, dot);
            const float exp_m = expf(m - m_new);
            const float exp_d = expf(dot - m_new);
            l = l * exp_m + exp_d;
#pragma unroll
            for (int c = 0; c < 8; ++c) { acc[c] = acc[c] * exp_m + exp_d * bf16_to_f32(vb[c]); }
            m = m_new;
        }
    }

    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_acc[8 * 256];
    if (lane == 0) {
        smem_m[warp_id] = m;
        smem_l[warp_id] = l;
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) { smem_acc[warp_id * 256 + d_base + c] = acc[c]; }
    __syncthreads();

    float mg = -1e30F;
#pragma unroll
    for (int w = 0; w < 8; ++w) { mg = fmaxf(mg, smem_m[w]); }
    float lg = 0.0F;
    float ag = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float lw = smem_l[w];
        if (lw > 0.0F) {
            const float ew = expf(smem_m[w] - mg);
            lg += lw * ew;
            ag += smem_acc[w * 256 + tid] * ew;
        }
    }
    out[q_off + tid] = (lg > 0.0F) ? f32_to_bf16(ag / lg) : f32_to_bf16(0.0F);
}

__global__ void attentive_correction_blk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ block_gate_in,
    const __nv_bfloat16* __restrict__ block_gate_bias,
    const __nv_bfloat16* __restrict__ block_rel_bias,
    const __nv_bfloat16* __restrict__ block_sink,
    const __nv_bfloat16* __restrict__ ctx_out,
    std::int32_t Hq, std::int32_t Hkv, std::int32_t blk_stride, std::int32_t max_slots,
    std::int32_t slot_idx, float scale, __nv_bfloat16* __restrict__ out) {
    constexpr int D = 256;
    const int tid = threadIdx.x;
    const int hq  = blockIdx.x % Hq;
    const int b   = blockIdx.x / Hq;
    const int hkv = hq / (Hq / Hkv);

    __shared__ float smem[8];
    __shared__ float logits_s[16];

    const std::int64_t q_off = (static_cast<std::int64_t>(b) * Hq + hq) * D + tid;
    const float q_val = bf16_to_f32(q[q_off]);

    const int n_keys = slot_idx + 1;
    float max_l = bf16_to_f32(block_sink[hq]);
    for (int j = 0; j < n_keys; ++j) {
        const std::int64_t kv_off =
            ((static_cast<std::int64_t>(b) * blk_stride + j) * Hkv + hkv) * D + tid;
        const float k_val = bf16_to_f32(k_blk[kv_off]);
        float dot = block_reduce_sum_256<D>(q_val * k_val, smem, tid) * scale;
        const int back = min(slot_idx - j, max_slots - 1);
        dot += bf16_to_f32(block_rel_bias[hq * max_slots + back]);
        if (tid == 0) { logits_s[j] = dot; }
        __syncthreads();
        max_l = fmaxf(max_l, logits_s[j]);
    }

    float denom = expf(bf16_to_f32(block_sink[hq]) - max_l);
    for (int j = 0; j < n_keys; ++j) {
        denom += expf(logits_s[j] - max_l);
    }
    const float log_total = max_l + logf(denom);

    float read = 0.0F;
    for (int j = 0; j < n_keys; ++j) {
        const float prob = expf(logits_s[j] - log_total);
        const std::int64_t kv_off =
            ((static_cast<std::int64_t>(b) * blk_stride + j) * Hkv + hkv) * D + tid;
        read += prob * bf16_to_f32(v_blk[kv_off]);
    }

    const int bias_col = min(slot_idx, max_slots - 1);
    const float gate = tanhf(bf16_to_f32(block_gate_in[b * Hq + hq]) +
                             bf16_to_f32(block_gate_bias[hq * max_slots + bias_col]));
    out[q_off] = f32_to_bf16(bf16_to_f32(ctx_out[q_off]) + read * gate);
}

__global__ void concat_last_dim_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                       __nv_bfloat16* out, std::int32_t H, std::int32_t T) {
    const std::int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::int32_t total = 2 * H * T;
    if (idx >= total) { return; }
    const std::int32_t row = idx % (2 * H);
    const std::int32_t col = idx / (2 * H);
    out[idx] = (row < H) ? a[col * H + row] : b[col * H + (row - H)];
}

__global__ void fill_positions_kernel(const std::int32_t* frontiers, std::int32_t stride,
                                          std::int32_t B, std::int32_t* out) {
    const std::int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= stride * B) { return; }
    const std::int32_t b = idx / stride;
    const std::int32_t s = idx % stride;
    out[idx] = frontiers[b] + s;
}

__global__ void gather_rows_kernel(const __nv_bfloat16* table, const std::int32_t* indices,
                                       std::int32_t W, std::int32_t B, __nv_bfloat16* out) {
    const std::int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * B) { return; }
    const std::int32_t b = idx / W;
    const std::int32_t w = idx % W;
    const std::int32_t src_col = indices[b];
    out[idx] = table[static_cast<std::int64_t>(src_col) * W + w];
}

__global__ void add_residual_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                      __nv_bfloat16* out, std::int32_t total) {
    const std::int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    out[idx] = f32_to_bf16(bf16_to_f32(a[idx]) + bf16_to_f32(b[idx]));
}

__global__ void slice_slots_kernel(const __nv_bfloat16* __restrict__ src,
                                   std::int32_t H, std::int32_t bs, std::int32_t B,
                                   std::int32_t start_slot, std::int32_t num_slots,
                                   __nv_bfloat16* __restrict__ dst) {
    const std::int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::int32_t total = H * B * num_slots;
    if (idx >= total) { return; }
    const std::int32_t h = idx % H;
    const std::int32_t rem = idx / H;
    const std::int32_t b = rem % B;
    const std::int32_t s = rem / B;
    const std::int64_t src_idx = (static_cast<std::int64_t>(b) * bs + (start_slot + s)) * H + h;
    dst[idx] = src[src_idx];
}

// Exact stride-256 per-thread Top-4 -> 1024-element Bitonic sort in shared memory -> exact Top-64.
__global__ void local_top64_kernel(const __nv_bfloat16* __restrict__ logits,
                                   std::int32_t V, std::int32_t* __restrict__ out_ids) {
    const std::int32_t col = blockIdx.x;
    const std::int32_t tid = threadIdx.x;
    const __nv_bfloat16* col_ptr = logits + static_cast<std::int64_t>(col) * V;

    float tv[4] = {-1e30F, -1e30F, -1e30F, -1e30F};
    std::int32_t ti[4] = {0, 0, 0, 0};

    for (std::int32_t r = tid; r < V; r += 256) {
        const float v = bf16_to_f32(col_ptr[r]);
        if (v > tv[3]) {
            tv[3] = v; ti[3] = r;
            if (tv[3] > tv[2]) { float tvt = tv[2]; tv[2] = tv[3]; tv[3] = tvt; std::int32_t tit = ti[2]; ti[2] = ti[3]; ti[3] = tit; }
            if (tv[2] > tv[1]) { float tvt = tv[1]; tv[1] = tv[2]; tv[2] = tvt; std::int32_t tit = ti[1]; ti[1] = ti[2]; ti[2] = tit; }
            if (tv[1] > tv[0]) { float tvt = tv[0]; tv[0] = tv[1]; tv[1] = tvt; std::int32_t tit = ti[0]; ti[0] = ti[1]; ti[1] = tit; }
        }
    }

    __shared__ float sv[1024];
    __shared__ std::int32_t si[1024];
    for (int k = 0; k < 4; ++k) {
        sv[tid * 4 + k] = tv[k];
        si[tid * 4 + k] = ti[k];
    }
    __syncthreads();

    // Bitonic sort descending on 1024 elements using 256 threads (4 elements per thread -> 2 pairs).
    for (int size = 2; size <= 1024; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int p = tid; p < 512; p += 256) {
                const int pos = 2 * p - (p & (stride - 1));
                const int partner = pos + stride;
                const bool dir = ((pos & size) == 0); // true = descending (larger first)
                const float a = sv[pos], b = sv[partner];
                if (dir ? (a < b) : (a > b)) {
                    sv[pos] = b; sv[partner] = a;
                    const std::int32_t ia = si[pos], ib = si[partner];
                    si[pos] = ib; si[partner] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid < 64) {
        out_ids[col * 64 + tid] = si[tid];
    }
}

__global__ void score_candidates_kernel(const __nv_bfloat16* __restrict__ h,
                                        const __nv_bfloat16* __restrict__ cand_rows,
                                        const std::int32_t* __restrict__ cand_ids,
                                        std::int32_t H, std::int32_t K, std::int32_t id_offset,
                                        std::int32_t* __restrict__ best_id,
                                        float* __restrict__ best_score) {
    const std::int32_t b = blockIdx.x;
    const std::int32_t tid = threadIdx.x;
    const std::int32_t warp_id = tid >> 5;
    const std::int32_t lane = tid & 31;

    const __nv_bfloat16* h_ptr = h + static_cast<std::int64_t>(b) * H;
    const __nv_bfloat16* rows_ptr = cand_rows + static_cast<std::int64_t>(b) * K * H;
    const std::int32_t* ids_ptr = cand_ids + static_cast<std::int64_t>(b) * K;

    float local_best = -1e30F;
    std::int32_t local_id = 0;

    for (std::int32_t c = warp_id; c < K; c += 8) {
        const __nv_bfloat16* w_ptr = rows_ptr + static_cast<std::int64_t>(c) * H;
        float dot = 0.0F;
        for (std::int32_t d = lane * 8; d < H; d += 256) {
            const uint4 hv = *reinterpret_cast<const uint4*>(&h_ptr[d]);
            const uint4 wv = *reinterpret_cast<const uint4*>(&w_ptr[d]);
            const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&hv);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot += bf16_to_f32(hb[i]) * bf16_to_f32(wb[i]);
            }
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        if (lane == 0 && dot > local_best) {
            local_best = dot;
            local_id = ids_ptr[c] + id_offset;
        }
    }

    __shared__ float smem_s[8];
    __shared__ std::int32_t smem_id[8];
    if (lane == 0) { smem_s[warp_id] = local_best; smem_id[warp_id] = local_id; }
    __syncthreads();
    if (tid == 0) {
        float bs = smem_s[0];
        std::int32_t bi = smem_id[0];
        for (int w = 1; w < 8; ++w) {
            if (smem_s[w] > bs) { bs = smem_s[w]; bi = smem_id[w]; }
        }
        best_id[b] = bi;
        best_score[b] = bs;
    }
}

__global__ void pick_best2_kernel(const std::int32_t* id0, const float* score0,
                                  const std::int32_t* id1, const float* score1,
                                  std::int32_t B, std::int32_t* out_id) {
    const std::int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) { return; }
    out_id[b] = (score0[b] >= score1[b]) ? id0[b] : id1[b];
}

} // namespace

void dfly2_prepare_slot0(const Tensor& anchor_emb, const Tensor& mtp_fused, const Tensor& mtp_gate,
                         const Tensor& mask_emb, Tensor& out_block, cudaStream_t stream) {
    const std::int32_t H = out_block.ne[0];
    const std::int32_t block_size = out_block.ne[1];
    const std::int32_t B = out_block.ne[2];
    const std::int32_t total = H * block_size * B;
    prepare_slot0_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(anchor_emb.data),
        static_cast<const __nv_bfloat16*>(mtp_fused.data),
        static_cast<const __nv_bfloat16*>(mtp_gate.data),
        static_cast<const __nv_bfloat16*>(mask_emb.data),
        static_cast<__nv_bfloat16*>(out_block.data), H, block_size, B);
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_partial_rope(Tensor& x, const Tensor& positions, std::int32_t rotary_dim,
                        float rope_theta, cudaStream_t stream) {
    const std::int32_t D = x.ne[0];
    const std::int32_t H = x.ne[1];
    const std::int32_t L = x.ne[2];
    const std::int32_t B = x.ne[3];
    const std::int32_t total = (rotary_dim / 2) * H * L * B;
    partial_rope_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x.data), static_cast<const std::int32_t*>(positions.data), D, H,
        L, B, rotary_dim, rope_theta);
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_kv_shared_attention(const Tensor& q, const Tensor& k_blk, const Tensor& v_blk,
                               const PagedKVBatchLayerView& kv_cache, const Tensor& table_rows,
                               const Tensor& anchor_pos, std::int32_t valid_blk_len, float scale,
                               Tensor& out, cudaStream_t stream) {
    const std::int32_t D  = q.ne[0];
    const std::int32_t Hq = q.ne[1];
    const std::int32_t L  = q.ne[2];
    const std::int32_t B  = q.ne[3];
    if (D != 256) { throw std::invalid_argument("dfly2_kv_shared_attention: D must be 256"); }
    const std::int32_t Hkv = kv_cache.num_kv_heads;
    const std::int32_t table_stride = kv_cache.block_tables.ne[0];
    const std::int32_t grid = B * Hq * L;
    const auto* kb = static_cast<const __nv_bfloat16*>(k_blk.data);
    const auto* vb = static_cast<const __nv_bfloat16*>(v_blk.data);
    if (kv_cache.storage == KvCacheStorage::Int8Group64) {
        kv_shared_attention_kernel<true><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), kb, vb,
            kv_cache.k_pages.data, kv_cache.v_pages.data,
            static_cast<const __half*>(kv_cache.k_scale_pages.data),
            static_cast<const __half*>(kv_cache.v_scale_pages.data),
            static_cast<const std::int32_t*>(kv_cache.block_tables.data), table_stride,
            static_cast<const std::int32_t*>(table_rows.data),
            static_cast<const std::int32_t*>(anchor_pos.data), Hq, Hkv, L, valid_blk_len, scale,
            static_cast<__nv_bfloat16*>(out.data));
    } else if (kv_cache.storage == KvCacheStorage::BFloat16) {
        kv_shared_attention_kernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), kb, vb,
            kv_cache.k_pages.data, kv_cache.v_pages.data, nullptr, nullptr,
            static_cast<const std::int32_t*>(kv_cache.block_tables.data), table_stride,
            static_cast<const std::int32_t*>(table_rows.data),
            static_cast<const std::int32_t*>(anchor_pos.data), Hq, Hkv, L, valid_blk_len, scale,
            static_cast<__nv_bfloat16*>(out.data));
    } else {
        throw std::invalid_argument("dfly2_kv_shared_attention: unsupported KV storage");
    }
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_attentive_correction_blk(const Tensor& q, const Tensor& k_blk, const Tensor& v_blk,
                                    const Tensor& block_gate_in, const Tensor& block_gate_bias,
                                    const Tensor& block_rel_bias, const Tensor& block_sink,
                                    const Tensor& ctx_out, std::int32_t slot_idx, float scale,
                                    Tensor& out, cudaStream_t stream) {
    const std::int32_t D  = q.ne[0];
    const std::int32_t Hq = q.ne[1];
    const std::int32_t B  = q.ne[3];
    if (D != 256) { throw std::invalid_argument("dfly2_attentive_correction_blk: D must be 256"); }
    const std::int32_t Hkv = k_blk.ne[1];
    const std::int32_t blk_stride = k_blk.ne[2];
    const std::int32_t max_slots = block_rel_bias.ne[0];
    attentive_correction_blk_kernel<<<B * Hq, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k_blk.data),
        static_cast<const __nv_bfloat16*>(v_blk.data),
        static_cast<const __nv_bfloat16*>(block_gate_in.data),
        static_cast<const __nv_bfloat16*>(block_gate_bias.data),
        static_cast<const __nv_bfloat16*>(block_rel_bias.data),
        static_cast<const __nv_bfloat16*>(block_sink.data),
        static_cast<const __nv_bfloat16*>(ctx_out.data), Hq, Hkv, blk_stride, max_slots, slot_idx,
        scale, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_concat_last_dim(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream) {
    const std::int32_t H = a.ne[0];
    const std::int32_t T = a.ne[1];
    const std::int32_t total = 2 * H * T;
    concat_last_dim_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.data), static_cast<const __nv_bfloat16*>(b.data),
        static_cast<__nv_bfloat16*>(out.data), H, T);
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_add_residual(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream) {
    const std::int32_t total = static_cast<std::int32_t>(a.numel());
    add_residual_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.data), static_cast<const __nv_bfloat16*>(b.data),
        static_cast<__nv_bfloat16*>(out.data), total);
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_fill_positions(const Tensor& frontiers, std::int32_t stride, Tensor& out,
                          cudaStream_t stream) {
    const std::int32_t B = static_cast<std::int32_t>(frontiers.numel());
    const std::int32_t total = stride * B;
    fill_positions_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const std::int32_t*>(frontiers.data), stride, B,
        static_cast<std::int32_t*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_gather_rows(const Tensor& table, const Tensor& indices, Tensor& out,
                       cudaStream_t stream) {
    const std::int32_t W = out.ne[0];
    const std::int32_t B = static_cast<std::int32_t>(indices.numel());
    const std::int32_t total = W * B;
    gather_rows_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(table.data),
        static_cast<const std::int32_t*>(indices.data), W, B,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_slice_slots(const Tensor& src, std::int32_t start_slot, std::int32_t num_slots,
                       Tensor& dst, cudaStream_t stream) {
    const std::int32_t H = src.ne[0];
    const std::int32_t bs = src.ne[1];
    const std::int32_t B = src.ne[2];
    const std::int32_t total = H * B * num_slots;
    slice_slots_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src.data), H, bs, B, start_slot, num_slots,
        static_cast<__nv_bfloat16*>(dst.data));
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_local_top64(const Tensor& logits, Tensor& out_ids, cudaStream_t stream) {
    const std::int32_t V = logits.ne[0];
    const std::int32_t C = static_cast<std::int32_t>(logits.numel() / V);
    local_top64_kernel<<<C, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), V,
        static_cast<std::int32_t*>(out_ids.data));
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_score_candidates(const Tensor& h, const Tensor& cand_rows, const Tensor& cand_ids,
                            std::int32_t id_offset, Tensor& best_id, Tensor& best_score,
                            cudaStream_t stream) {
    const std::int32_t H = h.ne[0];
    const std::int32_t B = h.ne[1];
    const std::int32_t K = cand_ids.ne[0];
    score_candidates_kernel<<<B, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(h.data),
        static_cast<const __nv_bfloat16*>(cand_rows.data),
        static_cast<const std::int32_t*>(cand_ids.data), H, K, id_offset,
        static_cast<std::int32_t*>(best_id.data), static_cast<float*>(best_score.data));
    CUDA_CHECK(cudaGetLastError());
}

void dfly2_pick_best2(const Tensor& id0, const Tensor& score0, const Tensor& id1,
                      const Tensor& score1, Tensor& out_id, cudaStream_t stream) {
    const std::int32_t B = static_cast<std::int32_t>(out_id.numel());
    pick_best2_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
        static_cast<const std::int32_t*>(id0.data), static_cast<const float*>(score0.data),
        static_cast<const std::int32_t*>(id1.data), static_cast<const float*>(score1.data), B,
        static_cast<std::int32_t*>(out_id.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
