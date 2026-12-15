#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace vecsearch {

enum class Metric : std::uint8_t { L2 = 0, InnerProduct = 1, Cosine = 2 };

inline constexpr std::uint32_t kInvalidId = std::numeric_limits<std::uint32_t>::max();

struct Neighbor {
    std::uint32_t id = kInvalidId;
    float distance = std::numeric_limits<float>::infinity();
};

inline bool operator<(const Neighbor& a, const Neighbor& b) noexcept {
    return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
}

inline bool operator>(const Neighbor& a, const Neighbor& b) noexcept { return b < a; }

struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<float> values;

    Matrix() = default;
    Matrix(std::size_t r, std::size_t c) : rows(r), cols(c), values(r * c) {}

    float* row(std::size_t i) noexcept { return values.data() + i * cols; }
    const float* row(std::size_t i) const noexcept { return values.data() + i * cols; }
    float* data() noexcept { return values.data(); }
    const float* data() const noexcept { return values.data(); }
};

struct IdMatrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<std::uint32_t> values;

    IdMatrix() = default;
    IdMatrix(std::size_t r, std::size_t c) : rows(r), cols(c), values(r * c) {}

    std::uint32_t* row(std::size_t i) noexcept { return values.data() + i * cols; }
    const std::uint32_t* row(std::size_t i) const noexcept { return values.data() + i * cols; }
};

std::string_view metric_name(Metric metric) noexcept;
Metric parse_metric(std::string_view name);

}
