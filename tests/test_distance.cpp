#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "test_util.hpp"
#include "vecsearch/distance.hpp"

using namespace vecsearch;

namespace {

void expect_close(double actual, double expected) {
    EXPECT_NEAR(actual, expected, 1e-4 * std::max(1.0, std::abs(expected)));
}

class KernelDims : public ::testing::TestWithParam<std::size_t> {};

TEST_P(KernelDims, L2MatchesReference) {
    const std::size_t dim = GetParam();
    const Matrix m = fixtures::gaussian(2, dim, 7 + dim);
    const double expected = fixtures::reference_distance(Metric::L2, m.row(0), m.row(1), dim);
    expect_close(l2_squared(m.row(0), m.row(1), dim), expected);
    expect_close(l2_squared_scalar(m.row(0), m.row(1), dim), expected);
}

TEST_P(KernelDims, DotMatchesReference) {
    const std::size_t dim = GetParam();
    const Matrix m = fixtures::gaussian(2, dim, 11 + dim);
    double expected = 0.0;
    for (std::size_t i = 0; i < dim; ++i) expected += static_cast<double>(m.row(0)[i]) * m.row(1)[i];
    expect_close(dot(m.row(0), m.row(1), dim), expected);
    expect_close(dot_scalar(m.row(0), m.row(1), dim), expected);
    expect_close(inner_product_distance(m.row(0), m.row(1), dim), 1.0 - expected);
}

TEST_P(KernelDims, Sq8KernelsMatchDecodedReference) {
    const std::size_t dim = GetParam();
    std::mt19937 rng(static_cast<unsigned>(dim));
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
    std::vector<std::uint8_t> code(dim);
    std::vector<float> query(dim), offset(dim), scale(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        code[i] = static_cast<std::uint8_t>(byte(rng));
        query[i] = uniform(rng);
        offset[i] = uniform(rng);
        scale[i] = std::abs(uniform(rng)) / 255.0f + 1e-4f;
    }
    double l2 = 0.0;
    double ip = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double x = static_cast<double>(offset[i]) + static_cast<double>(code[i]) * scale[i];
        l2 += (query[i] - x) * (query[i] - x);
        ip += query[i] * x;
    }
    expect_close(sq8_l2_squared(query.data(), code.data(), offset.data(), scale.data(), dim), l2);
    expect_close(sq8_dot(query.data(), code.data(), offset.data(), scale.data(), dim), ip);
}

INSTANTIATE_TEST_SUITE_P(Dims, KernelDims,
                         ::testing::Values(1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 128, 257, 960));

TEST(Distance, IdenticalVectorsHaveZeroL2) {
    const Matrix m = fixtures::gaussian(1, 128, 3);
    EXPECT_FLOAT_EQ(l2_squared(m.row(0), m.row(0), 128), 0.0f);
}

TEST(Distance, NormalizeProducesUnitVector) {
    Matrix m = fixtures::gaussian(1, 77, 5);
    normalize(m.row(0), 77);
    EXPECT_NEAR(dot(m.row(0), m.row(0), 77), 1.0f, 1e-5f);
}

TEST(Distance, NormalizeLeavesZeroVectorAlone) {
    std::vector<float> zero(16, 0.0f);
    normalize(zero.data(), zero.size());
    for (float v : zero) EXPECT_EQ(v, 0.0f);
}

TEST(Distance, DistanceFunctionFollowsMetric) {
    const Matrix m = fixtures::gaussian(2, 24, 9);
    EXPECT_FLOAT_EQ(distance(Metric::L2, m.row(0), m.row(1), 24), l2_squared(m.row(0), m.row(1), 24));
    EXPECT_FLOAT_EQ(distance(Metric::InnerProduct, m.row(0), m.row(1), 24),
                    inner_product_distance(m.row(0), m.row(1), 24));
    EXPECT_TRUE(uses_normalized_vectors(Metric::Cosine));
    EXPECT_FALSE(uses_normalized_vectors(Metric::L2));
}

TEST(Distance, ReportsBackend) {
    const auto name = simd_backend();
    EXPECT_TRUE(name == "avx2" || name == "neon" || name == "scalar");
}

TEST(Metric, NamesRoundTrip) {
    for (Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
        EXPECT_EQ(parse_metric(metric_name(m)), m);
    }
    EXPECT_EQ(parse_metric("angular"), Metric::Cosine);
    EXPECT_THROW(parse_metric("manhattan"), std::invalid_argument);
}

}
