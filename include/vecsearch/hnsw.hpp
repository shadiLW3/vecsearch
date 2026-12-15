#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "vecsearch/storage.hpp"
#include "vecsearch/types.hpp"

namespace vecsearch {

struct HnswParams {
    std::size_t m = 16;
    std::size_t ef_construction = 200;
    std::uint64_t seed = 100;
};

struct HnswStats {
    std::size_t nodes = 0;
    int max_level = -1;
    double mean_level0_degree = 0.0;
    std::size_t memory_bytes = 0;
};

template <class Storage>
class BasicHnsw {
public:
    BasicHnsw(std::size_t dim, Metric metric, std::size_t capacity, HnswParams params = {});
    ~BasicHnsw();
    BasicHnsw(BasicHnsw&&) noexcept;
    BasicHnsw& operator=(BasicHnsw&&) noexcept;
    BasicHnsw(const BasicHnsw&) = delete;
    BasicHnsw& operator=(const BasicHnsw&) = delete;

    void train(const float* data, std::size_t n);
    bool trained() const noexcept { return storage_.trained(); }

    std::uint32_t add(const float* vector);
    void add_batch(const float* data, std::size_t n, std::size_t threads = 0);

    std::vector<Neighbor> search(const float* query, std::size_t k, std::size_t ef) const;
    void search_batch(const float* queries, std::size_t nq, std::size_t k, std::size_t ef,
                      Neighbor* out, std::size_t threads = 0) const;

    std::size_t size() const noexcept;
    std::size_t dim() const noexcept { return dim_; }
    std::size_t capacity() const noexcept { return capacity_; }
    Metric metric() const noexcept { return metric_; }
    const HnswParams& params() const noexcept { return params_; }
    const Storage& storage() const noexcept { return storage_; }

    std::vector<std::uint32_t> neighbors(std::uint32_t id, int level) const;
    int level_of(std::uint32_t id) const { return levels_.at(id); }

    HnswStats stats() const;
    std::size_t memory_bytes() const noexcept;

    void save(const std::filesystem::path& path) const;
    static BasicHnsw load(const std::filesystem::path& path);

private:
    struct Sync;
    class VisitedList;

    std::uint32_t* links(std::uint32_t id, int level) noexcept;
    const std::uint32_t* links(std::uint32_t id, int level) const noexcept;

    int random_level();
    Neighbor greedy_descend(const float* query, Neighbor current, int from_level, int to_level,
                            bool locked) const;
    template <bool Locked>
    std::vector<Neighbor> search_layer(const float* query, Neighbor entry, std::size_t ef, int level,
                                       VisitedList& visited) const;
    std::vector<Neighbor> select_neighbors(const std::vector<Neighbor>& candidates,
                                           std::size_t limit) const;
    Neighbor connect(std::uint32_t id, const std::vector<Neighbor>& candidates, int level);

    std::size_t dim_ = 0;
    std::size_t capacity_ = 0;
    Metric metric_ = Metric::L2;
    HnswParams params_;
    std::size_t m0_ = 0;
    double level_mult_ = 0.0;

    Storage storage_;
    std::vector<std::uint32_t> level0_;
    std::vector<std::vector<std::uint32_t>> upper_;
    std::vector<std::uint8_t> levels_;
    std::uint32_t entry_point_ = kInvalidId;
    int max_level_ = -1;

    std::unique_ptr<Sync> sync_;
};

using HnswIndex = BasicHnsw<FloatStorage>;
using HnswSq8Index = BasicHnsw<Sq8Storage>;

extern template class BasicHnsw<FloatStorage>;
extern template class BasicHnsw<Sq8Storage>;

}
