#include "mikiri/core/gemm.hpp"

#include <stdexcept>

#if defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if MIKIRI_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>
#include <memory>
#include <new>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#endif

namespace mikiri {
namespace {

#if defined(__AVX512F__)
inline float hsum_f32x16(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m512 s0 = _mm512_setzero_ps();
            __m512 s1 = _mm512_setzero_ps();
            __m512 s2 = _mm512_setzero_ps();
            __m512 s3 = _mm512_setzero_ps();
            int32_t k = 0;
            for (; k + 16 <= K; k += 16) {
                __m512 bv = _mm512_loadu_ps(b + k);
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + k), bv, s0);
                s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1 + k), bv, s1);
                s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2 + k), bv, s2);
                s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3 + k), bv, s3);
            }
            float r0 = hsum_f32x16(s0);
            float r1 = hsum_f32x16(s1);
            float r2 = hsum_f32x16(s2);
            float r3 = hsum_f32x16(s3);
            for (; k < K; ++k) {
                float bv = b[k];
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m512 s0 = _mm512_setzero_ps();
            int32_t k = 0;
            for (; k + 16 <= K; k += 16) {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + k), _mm512_loadu_ps(b + k), s0);
            }
            float r0 = hsum_f32x16(s0);
            for (; k < K; ++k) r0 += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

// Each register holds the same 16 partial sums as a single dot product.
// Reuse each activation across Columns and each widened weight across Rows.
template<int Rows, int Columns>
inline void bf16_tile(
    int32_t N, int32_t K, const float* A, const uint16_t* B,
    const float* bias, float* C, bool add_to_c
) {
    __m512 sums[Rows][Columns] = {};
    int32_t k = 0;
    for (; k + 16 <= K; k += 16) {
        __m512 x[Rows];
        for (int i = 0; i < Rows; ++i) x[i] = _mm512_loadu_ps(A + static_cast<size_t>(i) * K + k);
        for (int j = 0; j < Columns; ++j) {
            const __m256i bits = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(B + static_cast<size_t>(j) * K + k));
            const __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
            for (int i = 0; i < Rows; ++i) sums[i][j] = _mm512_fmadd_ps(x[i], w, sums[i][j]);
        }
    }
    // Unroll both reductions to keep the accumulators in registers on GCC.
    float dots[Rows][Columns];
#pragma GCC unroll 4
    for (int i = 0; i < Rows; ++i) {
#pragma GCC unroll 4
        for (int j = 0; j < Columns; ++j) dots[i][j] = hsum_f32x16(sums[i][j]);
    }
    for (; k < K; ++k) {
        for (int j = 0; j < Columns; ++j) {
            const float w = bf16_to_f32(B[static_cast<size_t>(j) * K + k]);
            for (int i = 0; i < Rows; ++i) dots[i][j] += A[static_cast<size_t>(i) * K + k] * w;
        }
    }
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) {
            const float dot = dots[i][j];
            const float offset = bias ? bias[j] : 0.0f;
            float& out = C[static_cast<size_t>(i) * N + j];
            // Preserve the order of residual and bias in the original four-row and tail kernels.
            if (!add_to_c) out = dot + offset;
            else if constexpr (Rows == 4) out += dot + offset;
            else out = out + dot + offset;
        }
    }
}

template<int Rows>
void bf16_rows(
    int32_t N, int32_t K, const float* A, const uint16_t* B,
    const float* bias, float* C, bool add_to_c
) {
    constexpr int columns = 4;
    int32_t n = 0;
    for (; n + columns <= N; n += columns) {
        bf16_tile<Rows, columns>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
    for (; n < N; ++n) {
        bf16_tile<Rows, 1>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    for (; M >= 4; M -= 4) {
        bf16_rows<4>(N, K, A, B, bias, C, add_to_c);
        A += 4 * static_cast<size_t>(K);
        C += 4 * static_cast<size_t>(N);
    }
    switch (M) {
        case 3: bf16_rows<3>(N, K, A, B, bias, C, add_to_c); break;
        case 2: bf16_rows<2>(N, K, A, B, bias, C, add_to_c); break;
        case 1: bf16_rows<1>(N, K, A, B, bias, C, add_to_c); break;
    }
}

#elif defined(__AVX2__) && defined(__FMA__)
inline float hsum_f32x8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    return _mm_cvtss_f32(_mm_add_ss(s, shuf));
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps();
            __m256 s3 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 bv = _mm256_loadu_ps(b + k);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), bv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), bv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), bv, s3);
            }
            float r0 = hsum_f32x8(s0);
            float r1 = hsum_f32x8(s1);
            float r2 = hsum_f32x8(s2);
            float r3 = hsum_f32x8(s3);
            for (; k < K; ++k) {
                float bv = b[k];
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), _mm256_loadu_ps(b + k), s0);
            }
            float r0 = hsum_f32x8(s0);
            for (; k < K; ++k) r0 += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps();
            __m256 s3 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k));
                __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), bv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), bv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), bv, s3);
            }
            float r0 = hsum_f32x8(s0);
            float r1 = hsum_f32x8(s1);
            float r2 = hsum_f32x8(s2);
            float r3 = hsum_f32x8(s3);
            for (; k < K; ++k) {
                float bv = bf16_to_f32(b[k]);
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k));
                __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, s0);
            }
            float r0 = hsum_f32x8(s0);
            for (; k < K; ++k) r0 += a0[k] * bf16_to_f32(b[k]);
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

#elif defined(__wasm_simd128__)
inline float hsum_f32x4(v128_t v) {
    return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) +
           wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    for (int32_t m = 0; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            v128_t s = wasm_f32x4_splat(0.0f);
            int32_t k = 0;
            for (; k + 4 <= K; k += 4) {
                s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a0 + k), wasm_v128_load(b + k)));
            }
            float r = hsum_f32x4(s);
            for (; k < K; ++k) r += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r + bv_bias) : (r + bv_bias);
        }
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    for (int32_t m = 0; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            v128_t s = wasm_f32x4_splat(0.0f);
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                v128_t u16 = wasm_v128_load(b + k);
                v128_t lo = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(u16), 16);
                v128_t hi = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(u16), 16);
                s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a0 + k), lo));
                s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a0 + k + 4), hi));
            }
            float r = hsum_f32x4(s);
            for (; k < K; ++k) r += a0[k] * bf16_to_f32(b[k]);
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r + bv_bias) : (r + bv_bias);
        }
    }
}

#elif defined(__aarch64__) && defined(__ARM_NEON)
// AArch64 (Apple Silicon and others). The same Rows x Columns register tile as the AVX-512 kernels: each
// accumulator holds four partial sums of one dot product, each activation vector is reused across Columns
// and each widened weight vector across Rows. A 4 x 4 tile keeps 16 independent FMA chains in flight.
inline float32x4_t widen_bf16x4(uint16x4_t bits) {
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

struct F32Weights {
    using Element = float;
    static float32x4_t load(const float* p) { return vld1q_f32(p); }
    static float scalar(float v) { return v; }
};

struct BF16Weights {
    using Element = uint16_t;
    static float32x4_t load(const uint16_t* p) { return widen_bf16x4(vld1_u16(p)); }
    static float scalar(uint16_t v) { return bf16_to_f32(v); }
};

template<class W, int Rows, int Columns>
inline void neon_tile(
    int32_t N, int32_t K, const float* A, const typename W::Element* B,
    const float* bias, float* C, bool add_to_c
) {
    float32x4_t sums[Rows][Columns];
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) sums[i][j] = vdupq_n_f32(0.0f);
    }
    int32_t k = 0;
    for (; k + 4 <= K; k += 4) {
        float32x4_t x[Rows];
        for (int i = 0; i < Rows; ++i) x[i] = vld1q_f32(A + static_cast<size_t>(i) * K + k);
        for (int j = 0; j < Columns; ++j) {
            const float32x4_t w = W::load(B + static_cast<size_t>(j) * K + k);
            for (int i = 0; i < Rows; ++i) sums[i][j] = vfmaq_f32(sums[i][j], x[i], w);
        }
    }
    float dots[Rows][Columns];
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) dots[i][j] = vaddvq_f32(sums[i][j]);
    }
    for (; k < K; ++k) {
        for (int j = 0; j < Columns; ++j) {
            const float w = W::scalar(B[static_cast<size_t>(j) * K + k]);
            for (int i = 0; i < Rows; ++i) dots[i][j] += A[static_cast<size_t>(i) * K + k] * w;
        }
    }
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) {
            const float offset = bias ? bias[j] : 0.0f;
            float& out = C[static_cast<size_t>(i) * N + j];
            out = add_to_c ? out + (dots[i][j] + offset) : dots[i][j] + offset;
        }
    }
}

template<class W, int Rows>
void neon_rows(
    int32_t N, int32_t K, const float* A, const typename W::Element* B,
    const float* bias, float* C, bool add_to_c
) {
    constexpr int columns = 4;
    int32_t n = 0;
    for (; n + columns <= N; n += columns) {
        neon_tile<W, Rows, columns>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
    for (; n < N; ++n) {
        neon_tile<W, Rows, 1>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
}

template<class W>
void neon_gemm(
    int32_t M, int32_t N, int32_t K,
    const float* A, const typename W::Element* B, const float* bias, float* C, bool add_to_c
) {
    for (; M >= 4; M -= 4) {
        neon_rows<W, 4>(N, K, A, B, bias, C, add_to_c);
        A += 4 * static_cast<size_t>(K);
        C += 4 * static_cast<size_t>(N);
    }
    switch (M) {
        case 3: neon_rows<W, 3>(N, K, A, B, bias, C, add_to_c); break;
        case 2: neon_rows<W, 2>(N, K, A, B, bias, C, add_to_c); break;
        case 1: neon_rows<W, 1>(N, K, A, B, bias, C, add_to_c); break;
    }
}

#if MIKIRI_ACCELERATE
// Apple Silicon: Accelerate's SGEMM runs on the matrix coprocessor (AMX/SME), well ahead of the NEON tile
// for all but a few tiny shapes. It takes F32 only, so a BF16 weight that lies in a loaded model's storage
// is widened once and kept until that model is freed; any other BF16 matrix is widened per call.
// Copies are keyed by start and length: a model may hold BF16 views that start at the same byte but
// differ in extent, and each needs its own copy.
struct WeightKey {
    const uint16_t* data;
    size_t count;
    bool operator==(const WeightKey& other) const { return data == other.data && count == other.count; }
};

struct WeightKeyHash {
    size_t operator()(const WeightKey& key) const {
        return std::hash<const void*>()(key.data) ^ (std::hash<size_t>()(key.count) * 0x9E3779B97F4A7C15ull);
    }
};

struct WeightCopies {
    std::shared_mutex mutex;
    // Model buffers as integer address ranges: a lookup compares addresses from different allocations,
    // which pointer arithmetic does not define.
    std::vector<std::pair<uintptr_t, size_t>> storages;
    std::unordered_map<WeightKey, std::unique_ptr<float[]>, WeightKeyHash> copies;

    bool in_model_storage(const void* p, size_t bytes) const {
        const uintptr_t q = reinterpret_cast<uintptr_t>(p);
        for (const auto& [begin, size] : storages) {
            if (q >= begin && bytes <= size && q - begin <= size - bytes) return true;
        }
        return false;
    }
};

// Built in static storage and never destroyed. A model owned by a static in another translation unit can be
// freed after this file's statics, and its destructor still releases its storage here. Construction allocates
// nothing, so a model destructor that runs while memory is exhausted cannot fail here.
WeightCopies& weight_copies() {
    alignas(WeightCopies) static unsigned char storage[sizeof(WeightCopies)];
    static WeightCopies* registry = new (storage) WeightCopies();
    return *registry;
}

const float* widened_weights(const uint16_t* B, size_t count) {
    WeightCopies& registry = weight_copies();
    const WeightKey key{B, count};
    {
        std::shared_lock lock(registry.mutex);
        auto it = registry.copies.find(key);
        if (it != registry.copies.end()) return it->second.get();
        if (!registry.in_model_storage(B, count * sizeof(uint16_t))) {
            thread_local std::vector<float> scratch;
            scratch.resize(count);
            for (size_t i = 0; i < count; ++i) scratch[i] = bf16_to_f32(B[i]);
            return scratch.data();
        }
    }
    std::unique_lock lock(registry.mutex);
    auto it = registry.copies.find(key);
    if (it != registry.copies.end()) return it->second.get();
    // Publish the copy only once it is complete: a failed allocation must leave no entry behind.
    std::unique_ptr<float[]> copy(new float[count]);
    for (size_t i = 0; i < count; ++i) copy[i] = bf16_to_f32(B[i]);
    return registry.copies.emplace(key, std::move(copy)).first->second.get();
}

void accelerate_gemm(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
                float& out = C[static_cast<size_t>(m) * N + n];
                const float offset = bias ? bias[n] : 0.0f;
                out = add_to_c ? out + offset : offset;
            }
        }
        return;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, K, B, K, add_to_c ? 1.0f : 0.0f, C, N);
    if (bias) {
        for (int32_t m = 0; m < M; ++m) vDSP_vadd(C + static_cast<size_t>(m) * N, 1, bias, 1, C + static_cast<size_t>(m) * N, 1, N);
    }
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    accelerate_gemm(M, N, K, A, B, bias, C, add_to_c);
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    const size_t count = static_cast<size_t>(N) * static_cast<size_t>(K);
    accelerate_gemm(M, N, K, A, count ? widened_weights(B, count) : nullptr, bias, C, add_to_c);
}
#else
void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    neon_gemm<F32Weights>(M, N, K, A, B, bias, C, add_to_c);
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    neon_gemm<BF16Weights>(M, N, K, A, B, bias, C, add_to_c);
}
#endif

#else
void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                float bv = b[k];
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f;
            for (int32_t k = 0; k < K; ++k) r0 += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                float bv = bf16_to_f32(b[k]);
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f;
            for (int32_t k = 0; k < K; ++k) r0 += a0[k] * bf16_to_f32(b[k]);
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}
#endif

}  // namespace

#if MIKIRI_ACCELERATE
void register_weight_storage(const void* begin, size_t size) {
    WeightCopies& registry = weight_copies();
    std::unique_lock lock(registry.mutex);
    registry.storages.emplace_back(reinterpret_cast<uintptr_t>(begin), size);
}

void forget_weight_storage(const void* begin, size_t size) {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(begin);
    WeightCopies& registry = weight_copies();
    std::unique_lock lock(registry.mutex);
    for (auto it = registry.copies.begin(); it != registry.copies.end();) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(it->first.data);
        it = (p >= lo && p - lo < size) ? registry.copies.erase(it) : std::next(it);
    }
    auto it = std::find(registry.storages.begin(), registry.storages.end(), std::make_pair(lo, size));
    if (it != registry.storages.end()) registry.storages.erase(it);
}
#endif

#ifndef MIKIRI_GEMM
#define MIKIRI_GEMM linear_f32
#endif

void MIKIRI_GEMM(
    int32_t M, int32_t N, int32_t K,
    const float* A, const TensorView& B, const float* bias, float* C, bool add_to_c
) {
    if (B.shape.size() != 2 || B.shape[0] != N || B.shape[1] != K) {
        throw std::runtime_error("mikiri: linear_f32 weight shape mismatch");
    }
    if (B.dtype == DType::BF16) {
        gemm_nt_f32_bf16_impl(M, N, K, A, B.bf16(), bias, C, add_to_c);
    } else if (B.dtype == DType::F32) {
        gemm_nt_f32_f32_impl(M, N, K, A, B.f32(), bias, C, add_to_c);
    } else {
        throw std::runtime_error("mikiri: unsupported weight dtype in linear_f32");
    }
}

}  // namespace mikiri
