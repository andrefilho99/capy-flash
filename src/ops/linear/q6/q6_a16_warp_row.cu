#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/q6/q6_launch.h"
#include "ops/linear/q6/q6_operands.h"
#include "ops/linear/q6/q6_schedule.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

__device__ __forceinline__ std::uint32_t q6_wr_load_u32(const std::uint8_t* ptr) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint16_t q6_wr_load_u16_na(const std::uint8_t* ptr) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint16_t q6_wr_load_u16(const std::uint8_t* ptr) {
    std::uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return v;
}

template <int Tokens, int Phases, int MinBlocksPerSm>
__global__ __launch_bounds__(128, MinBlocksPerSm) void q6_a16_warp_row_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, int rows, int k, int padded_k) {
    constexpr int R = 4;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int row   = static_cast<int>(blockIdx.x) * R + warp;
    if (row >= rows) { return; }

    const std::int64_t code_base  = static_cast<std::int64_t>(row) * (padded_k / 2) + lane * 4;
    const std::int64_t high_base  = static_cast<std::int64_t>(row) * (padded_k / 4) + lane * 2;
    const std::int64_t scale_base = static_cast<std::int64_t>(row) * (padded_k / 32) + (lane >> 3) * 2;

    std::uint32_t packed[Phases];
    std::uint16_t high_bits[Phases];
    std::uint16_t scale_bits[Phases];

#pragma unroll
    for (int phase = 0; phase < Phases; ++phase) {
        packed[phase]     = q6_wr_load_u32(codes + code_base + phase * 128);
        high_bits[phase]  = q6_wr_load_u16_na(high + high_base + phase * 64);
        scale_bits[phase] = q6_wr_load_u16(scales + scale_base + phase * 8);
    }

    float acc[Tokens] = {};
#pragma unroll
    for (int phase = 0; phase < Phases; ++phase) {
        float w[8];
        Q6SimtDecodeAtom::decode_eight(packed[phase], high_bits[phase], scale_bits[phase], w);
        const std::int64_t xk = static_cast<std::int64_t>(phase) * 256 + lane * 8;
#pragma unroll
        for (int col = 0; col < Tokens; ++col) {
            const uint4 xv = load_vec<uint4>(x + static_cast<std::int64_t>(col) * k + xk);
            const float2 x0 = bf16x2_bits_to_float2(xv.x);
            const float2 x1 = bf16x2_bits_to_float2(xv.y);
            const float2 x2 = bf16x2_bits_to_float2(xv.z);
            const float2 x3 = bf16x2_bits_to_float2(xv.w);
            acc[col]        = fmaf(w[0], x0.x, acc[col]);
            acc[col]        = fmaf(w[1], x0.y, acc[col]);
            acc[col]        = fmaf(w[2], x1.x, acc[col]);
            acc[col]        = fmaf(w[3], x1.y, acc[col]);
            acc[col]        = fmaf(w[4], x2.x, acc[col]);
            acc[col]        = fmaf(w[5], x2.y, acc[col]);
            acc[col]        = fmaf(w[6], x3.x, acc[col]);
            acc[col]        = fmaf(w[7], x3.y, acc[col]);
        }
    }

#pragma unroll
    for (int col = 0; col < Tokens; ++col) {
        const float sum = warp_sum(acc[col]);
        if (lane == 0) {
            out[static_cast<std::int64_t>(col) * rows + row] = __float2bfloat16_rn(sum);
        }
    }
}

template <int Tokens>
void launch_t(const Q6LinearOperands& op, __nv_bfloat16* out, cudaStream_t stream) {
    constexpr int kMinBlocks = Tokens <= 4 ? 8 : 4;
    const dim3 grid((op.rows + 3) / 4);
    q6_a16_warp_row_kernel<Tokens, 8, kMinBlocks><<<grid, 128, 0, stream>>>(
        op.x, op.codes, op.high, op.scales, out, op.rows, op.k, op.padded_k);
}

} // namespace

void launch_q6_a16_warp_row_k2048(const Tensor& x, const Weight& weight, Tensor& out,
                                  cudaStream_t stream) {
    const auto op = q6_linear_operands(x, weight);
    validate_q6_operands(op);
    auto* dst = static_cast<__nv_bfloat16*>(out.data);
    switch (op.tokens) {
        case 1: launch_t<1>(op, dst, stream); break;
        case 2: launch_t<2>(op, dst, stream); break;
        case 3: launch_t<3>(op, dst, stream); break;
        case 4: launch_t<4>(op, dst, stream); break;
        case 5: launch_t<5>(op, dst, stream); break;
        case 6: launch_t<6>(op, dst, stream); break;
        case 7: launch_t<7>(op, dst, stream); break;
        case 8: launch_t<8>(op, dst, stream); break;
        default: throw std::invalid_argument("q6_a16_warp_row_k2048: tokens must be 1..8");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
