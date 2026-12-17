#include "mikiri/core/gemm.hpp"

namespace mikiri {

using Kernel = decltype(linear_f32);
Kernel linear_f32_baseline;
Kernel linear_f32_avx2;
Kernel linear_f32_avx512;

static Kernel* select_kernel() {
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        if (__builtin_cpu_supports("avx512f")) return linear_f32_avx512;
        return linear_f32_avx2;
    }
    return linear_f32_baseline;
}

void linear_f32(
    int32_t M, int32_t N, int32_t K,
    const float* A, const TensorView& B, const float* bias, float* C, bool add_to_c
) {
    static const auto kernel = select_kernel();
    kernel(M, N, K, A, B, bias, C, add_to_c);
}

}  // namespace mikiri
