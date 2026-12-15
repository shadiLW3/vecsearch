#include <cmath>
#include <cstdlib>
#include <cstring>

#include "vecsearch/distance.hpp"

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define VECSEARCH_X86 1
#include <immintrin.h>
#define VECSEARCH_AVX2 __attribute__((target("avx2,fma")))
#elif defined(__aarch64__)
#define VECSEARCH_NEON 1
#include <arm_neon.h>
#endif

namespace vecsearch {
namespace {

using Sq8Fn = float (*)(const float*, const std::uint8_t*, const float*, const float*,
                        std::size_t) noexcept;

struct Kernels {
    DistanceFn l2;
    DistanceFn dot;
    DistanceFn ip_distance;
    Sq8Fn sq8_l2;
    Sq8Fn sq8_dot;
    std::string_view name;
};

float l2_ref(const float* a, const float* b, std::size_t dim) noexcept {
    float acc[8] = {};
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        for (std::size_t j = 0; j < 8; ++j) {
            const float t = a[i + j] - b[i + j];
            acc[j] += t * t;
        }
    }
    float sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < dim; ++i) {
        const float t = a[i] - b[i];
        sum += t * t;
    }
    return sum;
}

float dot_ref(const float* a, const float* b, std::size_t dim) noexcept {
    float acc[8] = {};
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        for (std::size_t j = 0; j < 8; ++j) acc[j] += a[i + j] * b[i + j];
    }
    float sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

float ip_distance_ref(const float* a, const float* b, std::size_t dim) noexcept {
    return 1.0f - dot_ref(a, b, dim);
}

float sq8_l2_ref(const float* q, const std::uint8_t* code, const float* offset, const float* scale,
                 std::size_t dim) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float x = offset[i] + static_cast<float>(code[i]) * scale[i];
        const float t = q[i] - x;
        sum += t * t;
    }
    return sum;
}

float sq8_dot_ref(const float* q, const std::uint8_t* code, const float* offset, const float* scale,
                  std::size_t dim) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        sum += q[i] * (offset[i] + static_cast<float>(code[i]) * scale[i]);
    }
    return sum;
}

#if defined(VECSEARCH_X86)

VECSEARCH_AVX2 inline float hsum256(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

VECSEARCH_AVX2 float l2_avx2(const float* a, const float* b, std::size_t dim) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2);
        s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    s0 = _mm256_add_ps(s0, s2);
    s1 = _mm256_add_ps(s1, s3);
    for (; i + 16 <= dim; i += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    if (i + 8 <= dim) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        i += 8;
    }
    float sum = hsum256(_mm256_add_ps(s0, s1));
    for (; i < dim; ++i) {
        const float t = a[i] - b[i];
        sum += t * t;
    }
    return sum;
}

VECSEARCH_AVX2 float dot_avx2(const float* a, const float* b, std::size_t dim) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    s0 = _mm256_add_ps(s0, s2);
    s1 = _mm256_add_ps(s1, s3);
    for (; i + 16 <= dim; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    if (i + 8 <= dim) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        i += 8;
    }
    float sum = hsum256(_mm256_add_ps(s0, s1));
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

VECSEARCH_AVX2 float ip_distance_avx2(const float* a, const float* b, std::size_t dim) noexcept {
    return 1.0f - dot_avx2(a, b, dim);
}

VECSEARCH_AVX2 inline __m256 decode8(const std::uint8_t* code, const float* offset,
                                     const float* scale) noexcept {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code));
    const __m256 values = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
    return _mm256_fmadd_ps(values, _mm256_loadu_ps(scale), _mm256_loadu_ps(offset));
}

VECSEARCH_AVX2 float sq8_l2_avx2(const float* q, const std::uint8_t* code, const float* offset,
                                 const float* scale, std::size_t dim) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(q + i), decode8(code + i, offset + i, scale + i));
        s0 = _mm256_fmadd_ps(diff, diff, s0);
    }
    float sum = hsum256(s0);
    for (; i < dim; ++i) {
        const float t = q[i] - (offset[i] + static_cast<float>(code[i]) * scale[i]);
        sum += t * t;
    }
    return sum;
}

VECSEARCH_AVX2 float sq8_dot_avx2(const float* q, const std::uint8_t* code, const float* offset,
                                  const float* scale, std::size_t dim) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), decode8(code + i, offset + i, scale + i), s0);
    }
    float sum = hsum256(s0);
    for (; i < dim; ++i) sum += q[i] * (offset[i] + static_cast<float>(code[i]) * scale[i]);
    return sum;
}

#endif

#if defined(VECSEARCH_NEON)

float l2_neon(const float* a, const float* b, std::size_t dim) noexcept {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        const float32x4_t d2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        const float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
        s2 = vfmaq_f32(s2, d2, d2);
        s3 = vfmaq_f32(s3, d3, d3);
    }
    for (; i + 4 <= dim; i += 4) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        s0 = vfmaq_f32(s0, d0, d0);
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < dim; ++i) {
        const float t = a[i] - b[i];
        sum += t * t;
    }
    return sum;
}

float dot_neon(const float* a, const float* b, std::size_t dim) noexcept {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= dim; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

float ip_distance_neon(const float* a, const float* b, std::size_t dim) noexcept {
    return 1.0f - dot_neon(a, b, dim);
}

inline void decode8_neon(const std::uint8_t* code, const float* offset, const float* scale,
                         float32x4_t& lo, float32x4_t& hi) noexcept {
    const uint16x8_t wide = vmovl_u8(vld1_u8(code));
    const float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(wide)));
    const float32x4_t c1 = vcvtq_f32_u32(vmovl_high_u16(wide));
    lo = vfmaq_f32(vld1q_f32(offset), c0, vld1q_f32(scale));
    hi = vfmaq_f32(vld1q_f32(offset + 4), c1, vld1q_f32(scale + 4));
}

float sq8_l2_neon(const float* q, const std::uint8_t* code, const float* offset, const float* scale,
                  std::size_t dim) noexcept {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        float32x4_t lo;
        float32x4_t hi;
        decode8_neon(code + i, offset + i, scale + i, lo, hi);
        const float32x4_t d0 = vsubq_f32(vld1q_f32(q + i), lo);
        const float32x4_t d1 = vsubq_f32(vld1q_f32(q + i + 4), hi);
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < dim; ++i) {
        const float t = q[i] - (offset[i] + static_cast<float>(code[i]) * scale[i]);
        sum += t * t;
    }
    return sum;
}

float sq8_dot_neon(const float* q, const std::uint8_t* code, const float* offset, const float* scale,
                   std::size_t dim) noexcept {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        float32x4_t lo;
        float32x4_t hi;
        decode8_neon(code + i, offset + i, scale + i, lo, hi);
        s0 = vfmaq_f32(s0, vld1q_f32(q + i), lo);
        s1 = vfmaq_f32(s1, vld1q_f32(q + i + 4), hi);
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < dim; ++i) sum += q[i] * (offset[i] + static_cast<float>(code[i]) * scale[i]);
    return sum;
}

#endif

bool scalar_forced() noexcept {
    const char* value = std::getenv("VECSEARCH_FORCE_SCALAR");
    return value != nullptr && std::strcmp(value, "0") != 0 && value[0] != '\0';
}

Kernels select_kernels() noexcept {
    const Kernels scalar{l2_ref, dot_ref, ip_distance_ref, sq8_l2_ref, sq8_dot_ref, "scalar"};
    if (scalar_forced()) return scalar;
#if defined(VECSEARCH_X86)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return {l2_avx2, dot_avx2, ip_distance_avx2, sq8_l2_avx2, sq8_dot_avx2, "avx2"};
    }
#elif defined(VECSEARCH_NEON)
    return {l2_neon, dot_neon, ip_distance_neon, sq8_l2_neon, sq8_dot_neon, "neon"};
#endif
    return scalar;
}

const Kernels& kernels() noexcept {
    static const Kernels selected = select_kernels();
    return selected;
}

}

float l2_squared(const float* a, const float* b, std::size_t dim) noexcept {
    return kernels().l2(a, b, dim);
}

float dot(const float* a, const float* b, std::size_t dim) noexcept { return kernels().dot(a, b, dim); }

float inner_product_distance(const float* a, const float* b, std::size_t dim) noexcept {
    return kernels().ip_distance(a, b, dim);
}

float l2_squared_scalar(const float* a, const float* b, std::size_t dim) noexcept {
    return l2_ref(a, b, dim);
}

float dot_scalar(const float* a, const float* b, std::size_t dim) noexcept { return dot_ref(a, b, dim); }

float sq8_l2_squared(const float* query, const std::uint8_t* code, const float* offset,
                     const float* scale, std::size_t dim) noexcept {
    return kernels().sq8_l2(query, code, offset, scale, dim);
}

float sq8_dot(const float* query, const std::uint8_t* code, const float* offset, const float* scale,
              std::size_t dim) noexcept {
    return kernels().sq8_dot(query, code, offset, scale, dim);
}

DistanceFn distance_function(Metric metric) noexcept {
    return metric == Metric::L2 ? kernels().l2 : kernels().ip_distance;
}

float distance(Metric metric, const float* a, const float* b, std::size_t dim) noexcept {
    return distance_function(metric)(a, b, dim);
}

void normalize(float* vector, std::size_t dim) noexcept {
    const float norm = std::sqrt(dot(vector, vector, dim));
    if (norm <= 0.0f) return;
    const float inv = 1.0f / norm;
    for (std::size_t i = 0; i < dim; ++i) vector[i] *= inv;
}

bool uses_normalized_vectors(Metric metric) noexcept { return metric == Metric::Cosine; }

std::string_view simd_backend() noexcept { return kernels().name; }

}
