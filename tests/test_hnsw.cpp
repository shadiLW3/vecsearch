#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "test_util.hpp"
#include "vecsearch/eval.hpp"
#include "vecsearch/hnsw.hpp"

using namespace vecsearch;

namespace {

std::filesystem::path temp_file(const std::string& stem) {
    static std::atomic<int> counter{0};
    return std::filesystem::temp_directory_path() /
           (stem + "_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "_" +
            std::to_string(counter++) + ".bin");
}

template <class Index>
double measure_recall(const Index& index, const Matrix& queries, const IdMatrix& truth, std::size_t k,
                      std::size_t ef) {
    std::vector<Neighbor> results(queries.rows * k);
    index.search_batch(queries.data(), queries.rows, k, ef, results.data(), 2);
    return recall_at_k(results.data(), queries.rows, k, truth);
}

struct MetricCase {
    Metric metric;
    double min_recall;
};

class HnswMetrics : public ::testing::TestWithParam<MetricCase> {};

TEST_P(HnswMetrics, ReachesHighRecall) {
    const Metric metric = GetParam().metric;
    const Matrix base = fixtures::clustered(4000, 32, 40, 17);
    const Matrix queries = fixtures::clustered(100, 32, 40, 18);
    const IdMatrix truth = fixtures::brute_force(base, queries, 10, metric);

    HnswIndex index(32, metric, base.rows, HnswParams{16, 100, 1});
    index.add_batch(base.data(), base.rows, 1);
    EXPECT_EQ(index.size(), base.rows);
    EXPECT_GE(measure_recall(index, queries, truth, 10, 100), GetParam().min_recall);
}

INSTANTIATE_TEST_SUITE_P(AllMetrics, HnswMetrics,
                         ::testing::Values(MetricCase{Metric::L2, 0.95}, MetricCase{Metric::Cosine, 0.95},
                                           MetricCase{Metric::InnerProduct, 0.85}));

TEST(Hnsw, RecallGrowsWithEf) {
    const Matrix base = fixtures::gaussian(3000, 24, 31);
    const Matrix queries = fixtures::gaussian(100, 24, 32);
    const IdMatrix truth = fixtures::brute_force(base, queries, 10, Metric::L2);
    HnswIndex index(24, Metric::L2, base.rows, HnswParams{8, 64, 3});
    index.add_batch(base.data(), base.rows, 1);
    const double low = measure_recall(index, queries, truth, 10, 10);
    const double high = measure_recall(index, queries, truth, 10, 200);
    EXPECT_LT(low, high);
    EXPECT_GE(high, 0.95);
}

TEST(Hnsw, EveryVectorFindsItself) {
    const Matrix base = fixtures::clustered(2000, 16, 20, 41);
    HnswIndex index(16, Metric::L2, base.rows);
    index.add_batch(base.data(), base.rows, 1);
    std::size_t found = 0;
    for (std::size_t i = 0; i < base.rows; ++i) {
        const auto result = index.search(base.row(i), 1, 32);
        if (!result.empty() && result[0].id == i && result[0].distance == 0.0f) ++found;
    }
    EXPECT_GE(static_cast<double>(found) / static_cast<double>(base.rows), 0.995);
}

TEST(Hnsw, ParallelBuildKeepsQuality) {
    const Matrix base = fixtures::clustered(6000, 32, 60, 51);
    const Matrix queries = fixtures::clustered(100, 32, 60, 52);
    const IdMatrix truth = fixtures::brute_force(base, queries, 10, Metric::L2);
    HnswIndex index(32, Metric::L2, base.rows);
    index.add_batch(base.data(), base.rows, 4);
    EXPECT_EQ(index.size(), base.rows);
    EXPECT_GE(measure_recall(index, queries, truth, 10, 100), 0.95);
}

TEST(Hnsw, GraphInvariantsHold) {
    const Matrix base = fixtures::gaussian(1500, 12, 61);
    const HnswParams params{6, 50, 9};
    HnswIndex index(12, Metric::L2, base.rows, params);
    index.add_batch(base.data(), base.rows, 4);
    const HnswStats stats = index.stats();
    EXPECT_EQ(stats.nodes, base.rows);
    EXPECT_GE(stats.max_level, 1);
    EXPECT_GT(stats.mean_level0_degree, 1.0);

    for (std::uint32_t id = 0; id < base.rows; ++id) {
        for (int level = 0; level <= index.level_of(id); ++level) {
            const auto links = index.neighbors(id, level);
            const std::size_t limit = level == 0 ? 2 * params.m : params.m;
            EXPECT_LE(links.size(), limit);
            if (level == 0) EXPECT_FALSE(links.empty());
            std::set<std::uint32_t> unique(links.begin(), links.end());
            EXPECT_EQ(unique.size(), links.size());
            for (std::uint32_t other : links) {
                EXPECT_NE(other, id);
                ASSERT_LT(other, base.rows);
                EXPECT_GE(index.level_of(other), level);
            }
        }
    }
}

TEST(Hnsw, SaveLoadPreservesResults) {
    const Matrix base = fixtures::clustered(1500, 20, 15, 71);
    const Matrix queries = fixtures::gaussian(20, 20, 72);
    HnswIndex index(20, Metric::Cosine, 2000);
    index.add_batch(base.data(), base.rows, 2);

    const auto path = temp_file("vecsearch_hnsw");
    index.save(path);
    const HnswIndex restored = HnswIndex::load(path);
    std::filesystem::remove(path);

    EXPECT_EQ(restored.size(), index.size());
    EXPECT_EQ(restored.capacity(), index.capacity());
    EXPECT_EQ(restored.metric(), Metric::Cosine);
    for (std::size_t q = 0; q < queries.rows; ++q) {
        const auto a = index.search(queries.row(q), 10, 64);
        const auto b = restored.search(queries.row(q), 10, 64);
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t j = 0; j < a.size(); ++j) {
            EXPECT_EQ(a[j].id, b[j].id);
            EXPECT_FLOAT_EQ(a[j].distance, b[j].distance);
        }
    }
}

TEST(Hnsw, LoadedIndexAcceptsMoreVectors) {
    const Matrix base = fixtures::gaussian(600, 8, 73);
    HnswIndex index(8, Metric::L2, base.rows);
    index.add_batch(base.data(), 400, 2);
    const auto path = temp_file("vecsearch_grow");
    index.save(path);
    HnswIndex restored = HnswIndex::load(path);
    std::filesystem::remove(path);
    restored.add_batch(base.row(400), 200, 2);
    EXPECT_EQ(restored.size(), 600u);
    const auto found = restored.search(base.row(550), 1, 50);
    ASSERT_FALSE(found.empty());
    EXPECT_EQ(found[0].id, 550u);
}

TEST(Hnsw, LoadRejectsWrongStorageAndGarbage) {
    const Matrix base = fixtures::gaussian(50, 8, 81);
    HnswIndex index(8, Metric::L2, base.rows);
    index.add_batch(base.data(), base.rows, 1);
    const auto path = temp_file("vecsearch_kind");
    index.save(path);
    EXPECT_THROW(HnswSq8Index::load(path), std::runtime_error);
    std::filesystem::remove(path);

    const auto garbage = temp_file("vecsearch_garbage");
    {
        std::ofstream out(garbage, std::ios::binary);
        out << "definitely not an index";
    }
    EXPECT_THROW(HnswIndex::load(garbage), std::runtime_error);
    std::filesystem::remove(garbage);
}

TEST(Hnsw, BatchSearchMatchesSingle) {
    const Matrix base = fixtures::gaussian(1000, 16, 91);
    const Matrix queries = fixtures::gaussian(30, 16, 92);
    HnswIndex index(16, Metric::L2, base.rows);
    index.add_batch(base.data(), base.rows, 2);
    std::vector<Neighbor> batch(queries.rows * 7);
    index.search_batch(queries.data(), queries.rows, 7, 40, batch.data(), 4);
    for (std::size_t q = 0; q < queries.rows; ++q) {
        const auto single = index.search(queries.row(q), 7, 40);
        ASSERT_EQ(single.size(), 7u);
        for (std::size_t j = 0; j < 7; ++j) EXPECT_EQ(single[j].id, batch[q * 7 + j].id);
    }
}

TEST(Hnsw, SmallAndEmptyIndexes) {
    HnswIndex index(4, Metric::L2, 10);
    const float q[4] = {0, 0, 0, 0};
    EXPECT_TRUE(index.search(q, 5, 10).empty());

    const float a[4] = {1, 0, 0, 0};
    const float b[4] = {0, 2, 0, 0};
    index.add(a);
    index.add(b);
    const auto found = index.search(q, 5, 10);
    ASSERT_EQ(found.size(), 2u);
    EXPECT_EQ(found[0].id, 0u);
    EXPECT_EQ(found[1].id, 1u);
    EXPECT_TRUE(index.search(q, 0, 10).empty());

    std::vector<Neighbor> out(2 * 3);
    index.search_batch(q, 1, 3, 10, out.data(), 1);
    EXPECT_EQ(out[2].id, kInvalidId);
}

TEST(Hnsw, CapacityIsEnforced) {
    const Matrix base = fixtures::gaussian(8, 4, 101);
    HnswIndex index(4, Metric::L2, 5);
    EXPECT_THROW(index.add_batch(base.data(), 8, 1), std::length_error);
    index.add_batch(base.data(), 5, 1);
    EXPECT_THROW(index.add(base.row(5)), std::length_error);
    EXPECT_EQ(index.size(), 5u);
}

TEST(Hnsw, RejectsInvalidConfiguration) {
    EXPECT_THROW(HnswIndex(0, Metric::L2, 10), std::invalid_argument);
    EXPECT_THROW(HnswIndex(4, Metric::L2, 0), std::invalid_argument);
    EXPECT_THROW(HnswIndex(4, Metric::L2, 10, HnswParams{1, 10, 0}), std::invalid_argument);
}

TEST(Hnsw, MovedIndexStillWorks) {
    const Matrix base = fixtures::gaussian(200, 8, 111);
    HnswIndex original(8, Metric::L2, base.rows);
    original.add_batch(base.data(), base.rows, 2);
    HnswIndex moved = std::move(original);
    const auto found = moved.search(base.row(17), 1, 20);
    ASSERT_FALSE(found.empty());
    EXPECT_EQ(found[0].id, 17u);
}

TEST(HnswSq8, RequiresTraining) {
    HnswSq8Index index(8, Metric::L2, 10);
    const float v[8] = {};
    EXPECT_FALSE(index.trained());
    EXPECT_THROW(index.add(v), std::logic_error);
}

class Sq8Metrics : public ::testing::TestWithParam<MetricCase> {};

TEST_P(Sq8Metrics, KeepsRecallWithQuarterMemory) {
    const Metric metric = GetParam().metric;
    const Matrix base = fixtures::clustered(4000, 64, 40, 121);
    const Matrix queries = fixtures::clustered(100, 64, 40, 122);
    const IdMatrix truth = fixtures::brute_force(base, queries, 10, metric);

    HnswIndex full(64, metric, base.rows);
    full.add_batch(base.data(), base.rows, 4);
    HnswSq8Index compact(64, metric, base.rows);
    compact.train(base.data(), base.rows);
    compact.add_batch(base.data(), base.rows, 4);

    EXPECT_GE(measure_recall(compact, queries, truth, 10, 128), GetParam().min_recall);
    EXPECT_EQ(compact.storage().bytes_per_vector() * 4, full.storage().bytes_per_vector());
    EXPECT_LT(compact.memory_bytes(), full.memory_bytes());

    const auto path = temp_file("vecsearch_sq8");
    compact.save(path);
    const HnswSq8Index restored = HnswSq8Index::load(path);
    std::filesystem::remove(path);
    EXPECT_DOUBLE_EQ(measure_recall(restored, queries, truth, 10, 128),
                     measure_recall(compact, queries, truth, 10, 128));
}

INSTANTIATE_TEST_SUITE_P(AllMetrics, Sq8Metrics,
                         ::testing::Values(MetricCase{Metric::L2, 0.9}, MetricCase{Metric::Cosine, 0.9},
                                           MetricCase{Metric::InnerProduct, 0.8}));

}
