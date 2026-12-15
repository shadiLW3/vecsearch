#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "vecsearch/types.hpp"

namespace vecsearch::fixtures {

inline Matrix gaussian(std::size_t rows, std::size_t cols, std::uint64_t seed, float stddev = 1.0f) {
    Matrix m(rows, cols);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    for (float& v : m.values) v = dist(rng);
    return m;
}

inline Matrix clustered(std::size_t rows, std::size_t cols, std::size_t clusters, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    const Matrix centers = gaussian(clusters, cols, seed ^ 0x9e3779b97f4a7c15ULL, 3.0f);
    std::uniform_int_distribution<std::size_t> pick(0, clusters - 1);
    std::normal_distribution<float> noise(0.0f, 1.0f);
    Matrix m(rows, cols);
    for (std::size_t r = 0; r < rows; ++r) {
        const float* c = centers.row(pick(rng));
        for (std::size_t j = 0; j < cols; ++j) m.row(r)[j] = c[j] + noise(rng);
    }
    return m;
}

inline double reference_distance(Metric metric, const float* a, const float* b, std::size_t dim) {
    if (metric == Metric::L2) {
        double s = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            const double t = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            s += t * t;
        }
        return s;
    }
    double d = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        d += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (metric == Metric::Cosine) return 1.0 - d / (std::sqrt(na) * std::sqrt(nb));
    return 1.0 - d;
}

inline IdMatrix brute_force(const Matrix& base, const Matrix& queries, std::size_t k, Metric metric) {
    IdMatrix truth(queries.rows, k);
    std::vector<std::pair<double, std::uint32_t>> scored(base.rows);
    for (std::size_t q = 0; q < queries.rows; ++q) {
        for (std::size_t i = 0; i < base.rows; ++i) {
            scored[i] = {reference_distance(metric, queries.row(q), base.row(i), base.cols),
                         static_cast<std::uint32_t>(i)};
        }
        std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k), scored.end());
        for (std::size_t j = 0; j < k; ++j) truth.row(q)[j] = scored[j].second;
    }
    return truth;
}

}
