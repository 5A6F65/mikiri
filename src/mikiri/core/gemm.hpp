// Portable SIMD GEMM (F32 activations x BF16/F32 weights -> F32 output).
#pragma once

#include "mikiri/core/model.hpp"

#include <cstdint>
#include <cstddef>
#include <cstring>

#if defined(__APPLE__) && defined(__aarch64__) && !defined(MIKIRI_ACCELERATE)
#define MIKIRI_ACCELERATE 1
#endif

namespace mikiri {

inline float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_rne(float val) {
    uint32_t u = 0;
    std::memcpy(&u, &val, sizeof(uint32_t));
    // Preserve NaN payload cleanly; round-to-nearest-even otherwise.
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

// Computes C[M, N] = A[M, K] @ B[N, K]^T (+ bias[N] if non-null), accumulating into C if add_to_c is true.
void linear_f32(
    int32_t M,
    int32_t N,
    int32_t K,
    const float* A,
    const TensorView& B,
    const float* bias,
    float* C,
    bool add_to_c = false
);

#if MIKIRI_ACCELERATE
// A model's weight buffer: linear_f32 keeps F32 copies of the BF16 matrices inside it from registration
// until forget_weight_storage, which the model calls before it frees the buffer.
void register_weight_storage(const void* begin, size_t size);
void forget_weight_storage(const void* begin, size_t size);
#endif

}  // namespace mikiri
