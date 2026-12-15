#pragma once

#include <cstddef>
#include <vector>

#include "vecsearch/distance.hpp"
#include "vecsearch/types.hpp"

namespace vecsearch {

class FlatIndex {
public:
    FlatIndex(std::size_t dim, Metric metric);

    void add(const float* data, std::size_t n);

    std::vector<Neighbor> search(const float* query, std::size_t k) const;
    void search_batch(const float* queries, std::size_t nq, std::size_t k, Neighbor* out,
                      std::size_t threads = 0) const;

    std::size_t size() const noexcept { return size_; }
    std::size_t dim() const noexcept { return dim_; }
    Metric metric() const noexcept { return metric_; }

private:
    void search_into(const float* query, std::size_t k, Neighbor* out) const;

    std::size_t dim_;
    Metric metric_;
    DistanceFn fn_;
    std::size_t size_ = 0;
    std::vector<float> data_;
};

}
