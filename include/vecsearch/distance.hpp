#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "vecsearch/types.hpp"

namespace vecsearch {

using DistanceFn = float (*)(const float*, const float*, std::size_t) noexcept;

float l2_squared(const float* a, const float* b, std::size_t dim) noexcept;
float dot(const float* a, const float* b, std::size_t dim) noexcept;
float inner_product_distance(const float* a, const float* b, std::size_t dim) noexcept;

float l2_squared_scalar(const float* a, const float* b, std::size_t dim) noexcept;
float dot_scalar(const float* a, const float* b, std::size_t dim) noexcept;

float sq8_l2_squared(const float* query, const std::uint8_t* code, const float* offset,
                     const float* scale, std::size_t dim) noexcept;
float sq8_dot(const float* query, const std::uint8_t* code, const float* offset, const float* scale,
              std::size_t dim) noexcept;

DistanceFn distance_function(Metric metric) noexcept;
float distance(Metric metric, const float* a, const float* b, std::size_t dim) noexcept;

void normalize(float* vector, std::size_t dim) noexcept;
bool uses_normalized_vectors(Metric metric) noexcept;

std::string_view simd_backend() noexcept;

inline void prefetch(const void* address) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(address, 0, 3);
#else
    (void)address;
#endif
}

}
