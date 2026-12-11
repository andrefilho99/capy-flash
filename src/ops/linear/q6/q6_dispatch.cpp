#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/q6/q6_launch.h"
#include "ops/linear/q6/q6_shapes.h"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Q6Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
    ShapeEntry{248320, 5120, select_q6_n248320_k5120},
    ShapeEntry{248320, 2560, select_q6_n248320_k2560},
    ShapeEntry{1152, 1536, select_q6_n1152_k1536},
    // Qwen4Exp at tp 2: one rank's vocabulary half of the Q6 output head.
    ShapeEntry{124160, 2560, select_q6_n124160_k2560},
    // Qwen4Exp at hidden 2048 (Qwen4-35B-A3B): the output head and its tp 2 vocabulary half, on the
    // routes and T selection of the K = 2560 head and half.
    ShapeEntry{248320, 2048, [](std::int32_t t) { return t >= 2 && t <= 6 ? launch_q6_a16_warp_row_k2048 : select_q6_n248320_k2560(t); }},
    ShapeEntry{124160, 2048, [](std::int32_t t) { return t >= 2 && t <= 6 ? launch_q6_a16_warp_row_k2048 : select_q6_n124160_k2560(t); }},
};
} // namespace

// Qwen4Exp draft proposal heads, rows of the K = 2560 output head and of the K = 2048 one of
// hidden 2048 (a prefix view or the gathered rows of a draft token shortlist,
// models/qwen3_5/execution/qwen4_draft_head.h): any row count below the full head, T = 1 only
// (the proposal runs one GEMV per column).
constexpr std::array kDraftHeadK{2560, 2048};
constexpr std::int32_t kDraftHeadMaxRows = 248320;

Q6Launch select_q6_draft_head(std::int32_t k, std::int32_t t) {
    if (t == 1) return launch_q6_a16_gemv_r8_w1_g8_s4_cg;
    if (k == 2048 && t >= 2 && t <= 6) return launch_q6_a16_warp_row_k2048;
    return select_q6_n124160_k2560(t);
}

Q6Launch select_q6_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("q6 linear: T must be positive");
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    if (std::find(kDraftHeadK.begin(), kDraftHeadK.end(), k) != kDraftHeadK.end() && n > 0 &&
        n < kDraftHeadMaxRows) {
        return select_q6_draft_head(k, t);
    }
    throw std::invalid_argument("q6 linear: unsupported shape");
}

Q6Launch select_q6_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q6 linear: unsupported policy");
    return select_q6_a16_launch(n, k, t);
}

void q6_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream) {
    select_q6_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
