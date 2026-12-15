#include <gtest/gtest.h>

#include <vector>

#include "test_util.hpp"
#include "vecsearch/eval.hpp"
#include "vecsearch/flat_index.hpp"

using namespace vecsearch;

namespace {

class FlatMetrics : public ::testing::TestWithParam<Metric> {};

TEST_P(FlatMetrics, MatchesBruteForce) {
    const Metric metric = GetParam();
    const Matrix base = fixtures::gaussian(800, 20, 1);
    const Matrix queries = fixtures::gaussian(25, 20, 2);
    FlatIndex index(20, metric);
    index.add(base.data(), base.rows);

    const std::size_t k = 10;
    std::vector<Neighbor> results(queries.rows * k);
    index.search_batch(queries.data(), queries.rows, k, results.data(), 4);
    const IdMatrix truth = fixtures::brute_force(base, queries, k, metric);
    EXPECT_GE(recall_at_k(results.data(), queries.rows, k, truth), 0.999);

    for (std::size_t q = 0; q < queries.rows; ++q) {
        for (std::size_t j = 1; j < k; ++j) {
            EXPECT_LE(results[q * k + j - 1].distance, results[q * k + j].distance);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(AllMetrics, FlatMetrics,
                         ::testing::Values(Metric::L2, Metric::InnerProduct, Metric::Cosine));

TEST(FlatIndex, KLargerThanSizeReturnsEverything) {
    const Matrix base = fixtures::gaussian(5, 8, 3);
    FlatIndex index(8, Metric::L2);
    index.add(base.data(), base.rows);
    const auto found = index.search(base.row(0), 50);
    ASSERT_EQ(found.size(), 5u);
    EXPECT_EQ(found.front().id, 0u);
    EXPECT_FLOAT_EQ(found.front().distance, 0.0f);
}

TEST(FlatIndex, BatchMatchesSingleQueries) {
    const Matrix base = fixtures::gaussian(300, 16, 5);
    const Matrix queries = fixtures::gaussian(10, 16, 6);
    FlatIndex index(16, Metric::L2);
    index.add(base.data(), base.rows);
    std::vector<Neighbor> batch(queries.rows * 5);
    index.search_batch(queries.data(), queries.rows, 5, batch.data(), 3);
    for (std::size_t q = 0; q < queries.rows; ++q) {
        const auto single = index.search(queries.row(q), 5);
        for (std::size_t j = 0; j < 5; ++j) EXPECT_EQ(single[j].id, batch[q * 5 + j].id);
    }
}

TEST(FlatIndex, CosineIgnoresMagnitude) {
    const Matrix base = fixtures::gaussian(100, 12, 7);
    FlatIndex index(12, Metric::Cosine);
    index.add(base.data(), base.rows);
    std::vector<float> scaled(base.row(42), base.row(42) + 12);
    for (float& v : scaled) v *= 9.5f;
    const auto found = index.search(scaled.data(), 1);
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].id, 42u);
    EXPECT_NEAR(found[0].distance, 0.0f, 1e-5f);
}

TEST(FlatIndex, EmptyIndexReturnsNothing) {
    FlatIndex index(4, Metric::L2);
    const float q[4] = {1, 2, 3, 4};
    EXPECT_TRUE(index.search(q, 3).empty());
}

}
