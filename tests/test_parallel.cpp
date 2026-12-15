#include <gtest/gtest.h>

#include <atomic>
#include <stdexcept>
#include <vector>

#include "vecsearch/eval.hpp"
#include "vecsearch/parallel.hpp"

using namespace vecsearch;

namespace {

TEST(Parallel, VisitsEveryIndexOnce) {
    std::vector<std::atomic<int>> hits(1000);
    parallel_for(0, hits.size(), 8, [&](std::size_t i) { hits[i].fetch_add(1); });
    for (const auto& h : hits) EXPECT_EQ(h.load(), 1);
}

TEST(Parallel, PropagatesExceptions) {
    EXPECT_THROW(parallel_for(0, 100, 4,
                              [](std::size_t i) {
                                  if (i == 37) throw std::runtime_error("boom");
                              }),
                 std::runtime_error);
}

TEST(Parallel, HandlesEmptyRange) {
    int calls = 0;
    parallel_for(5, 5, 4, [&](std::size_t) { ++calls; });
    EXPECT_EQ(calls, 0);
}

TEST(Eval, RecallCountsOverlap) {
    IdMatrix truth(2, 2);
    truth.values = {1, 2, 3, 4};
    const Neighbor results[4] = {{2, 0.f}, {9, 0.f}, {4, 0.f}, {3, 0.f}};
    EXPECT_DOUBLE_EQ(recall_at_k(results, 2, 2, truth), 0.75);
    const IdMatrix ids = to_ids(results, 2, 2);
    EXPECT_EQ(ids.values, (std::vector<std::uint32_t>{2, 9, 4, 3}));
    EXPECT_THROW(recall_at_k(results, 3, 2, truth), std::invalid_argument);
}

}
