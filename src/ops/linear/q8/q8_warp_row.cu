#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_launch.h"
#include "ops/linear/q8/q8_warp_row_launch.cuh"

#include "ops/linear/q8/q8_output.cuh"

namespace ninfer::ops::detail {
void launch_q8_a16_warp_row_r4_p10(const Tensor& x, const Weight& w, Tensor& out,
                                   cudaStream_t stream) {
    q8_with_output(out, out.ne[0], [&](auto output) {
        launch_q8_a16_warp_row<q8_instances::WarpRowR4P10>(q8_linear_operands(x, w), output,
                                                           LinearIdentityEpilogue{}, stream);
    });
}

void launch_q8_a16_warp_row_r4_p3(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    q8_with_output(out, out.ne[0], [&](auto output) {
        launch_q8_a16_warp_row<q8_instances::WarpRowR4P3>(q8_linear_operands(x, w), output,
                                                          LinearIdentityEpilogue{}, stream);
    });
}

void launch_q8_a16_warp_row_r2_w2_p5(const Tensor& x, const Weight& w, Tensor& out,
                                     cudaStream_t stream) {
    q8_with_output(out, out.ne[0], [&](auto output) {
        launch_q8_a16_warp_row<q8_instances::WarpRowR2W2P5>(q8_linear_operands(x, w), output,
                                                            LinearIdentityEpilogue{}, stream);
    });
}

void launch_q8_a16_warp_row_r4_p10_t8(const Tensor& x, const Weight& w, Tensor& out,
                                      cudaStream_t stream) {
    q8_with_output(out, out.ne[0], [&](auto output) {
        launch_q8_a16_warp_row<q8_instances::WarpRowR4P10T8>(q8_linear_operands(x, w), output,
                                                             LinearIdentityEpilogue{}, stream);
    });
}

void launch_q8_a16_warp_row_r4_p3_t8(const Tensor& x, const Weight& w, Tensor& out,
                                     cudaStream_t stream) {
    q8_with_output(out, out.ne[0], [&](auto output) {
        launch_q8_a16_warp_row<q8_instances::WarpRowR4P3T8>(q8_linear_operands(x, w), output,
                                                            LinearIdentityEpilogue{}, stream);
    });
}

void launch_q8_a16_warp_row_r4_p8(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    q8_with_output(out, out.ne[0], [&](auto output) {
        launch_q8_a16_warp_row<q8_instances::WarpRowR4P8>(q8_linear_operands(x, w), output,
                                                          LinearIdentityEpilogue{}, stream);
    });
}

void launch_q8_a16_warp_row_r4_p8_t8(const Tensor& x, const Weight& w, Tensor& out,
                                     cudaStream_t stream) {
    q8_with_output(out, out.ne[0], [&](auto output) {
        launch_q8_a16_warp_row<q8_instances::WarpRowR4P8T8>(q8_linear_operands(x, w), output,
                                                            LinearIdentityEpilogue{}, stream);
    });
}

void launch_q8_a16_warp_row_r4_p2(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    q8_with_output(out, out.ne[0], [&](auto output) {
        launch_q8_a16_warp_row<q8_instances::WarpRowR4P2>(q8_linear_operands(x, w), output,
                                                          LinearIdentityEpilogue{}, stream);
    });
}

void launch_q8_a16_warp_row_r4_p2_t8(const Tensor& x, const Weight& w, Tensor& out,
                                     cudaStream_t stream) {
    q8_with_output(out, out.ne[0], [&](auto output) {
        launch_q8_a16_warp_row<q8_instances::WarpRowR4P2T8>(q8_linear_operands(x, w), output,
                                                            LinearIdentityEpilogue{}, stream);
    });
}

void launch_q8_a16_warp_row_r4_p4(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), w.n};
    launch_q8_a16_warp_row<q8_instances::WarpRowR4P4>(q8_linear_operands(x, w), output,
                                                      LinearIdentityEpilogue{}, stream);
}

void launch_q8_a16_warp_row_r4_p4_t8(const Tensor& x, const Weight& w, Tensor& out,
                                     cudaStream_t stream) {
    LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), w.n};
    launch_q8_a16_warp_row<q8_instances::WarpRowR4P4T8>(q8_linear_operands(x, w), output,
                                                        LinearIdentityEpilogue{}, stream);
}

void launch_q8_a16_warp_row_r4_p12(const Tensor& x, const Weight& w, Tensor& out,
                                   cudaStream_t stream) {
    LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), w.n};
    launch_q8_a16_warp_row<q8_instances::WarpRowR4P12>(q8_linear_operands(x, w), output,
                                                       LinearIdentityEpilogue{}, stream);
}

void launch_q8_a16_warp_row_r4_p12_t8(const Tensor& x, const Weight& w, Tensor& out,
                                      cudaStream_t stream) {
    LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), w.n};
    launch_q8_a16_warp_row<q8_instances::WarpRowR4P12T8>(q8_linear_operands(x, w), output,
                                                         LinearIdentityEpilogue{}, stream);
}

#define DEFINE_WARP_ROW_LAUNCHER(fn_name, sched)                                                 \
    void fn_name(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {           \
        LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), w.n};                     \
        launch_q8_a16_warp_row<q8_instances::sched>(q8_linear_operands(x, w), output,            \
                                                    LinearIdentityEpilogue{}, stream);           \
    }

DEFINE_WARP_ROW_LAUNCHER(launch_q8_a16_warp_row_r1_w4_p2, WarpRowR1W4P2)
DEFINE_WARP_ROW_LAUNCHER(launch_q8_a16_warp_row_r1_w4_p2_t8, WarpRowR1W4P2T8)
DEFINE_WARP_ROW_LAUNCHER(launch_q8_a16_warp_row_r2_w2_p8, WarpRowR2W2P8)
DEFINE_WARP_ROW_LAUNCHER(launch_q8_a16_warp_row_r2_w2_p8_t8, WarpRowR2W2P8T8)
DEFINE_WARP_ROW_LAUNCHER(launch_q8_a16_warp_row_r2_w2_p12, WarpRowR2W2P12)
DEFINE_WARP_ROW_LAUNCHER(launch_q8_a16_warp_row_r2_w2_p12_t8, WarpRowR2W2P12T8)
DEFINE_WARP_ROW_LAUNCHER(launch_q8_a16_warp_row_r1_w4_p10, WarpRowR1W4P10)
DEFINE_WARP_ROW_LAUNCHER(launch_q8_a16_warp_row_r1_w4_p10_t8, WarpRowR1W4P10T8)
#undef DEFINE_WARP_ROW_LAUNCHER

} // namespace ninfer::ops::detail
