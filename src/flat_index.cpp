#include "vecsearch/flat_index.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "vecsearch/parallel.hpp"

namespace vecsearch {

FlatIndex::FlatIndex(std::size_t dim, Metric metric)
    : dim_(dim), metric_(metric), fn_(distance_function(metric)) {
    if (dim == 0) throw std::invalid_argument("dimension must be positive");
}

void FlatIndex::add(const float* data, std::size_t n) {
    const std::size_t start = data_.size();
    data_.insert(data_.end(), data, data + n * dim_);
    if (uses_normalized_vectors(metric_)) {
        for (std::size_t r = 0; r < n; ++r) normalize(data_.data() + start + r * dim_, dim_);
    }
    size_ += n;
}

void FlatIndex::search_into(const float* query, std::size_t k, Neighbor* out) const {
    std::vector<float> prepared(query, query + dim_);
    if (uses_normalized_vectors(metric_)) normalize(prepared.data(), dim_);

    const std::size_t keep = std::min(k, size_);
    std::vector<Neighbor> heap;
    heap.reserve(keep + 1);
    for (std::size_t i = 0; i < size_ && keep > 0; ++i) {
        const float d = fn_(prepared.data(), data_.data() + i * dim_, dim_);
        const Neighbor candidate{static_cast<std::uint32_t>(i), d};
        if (heap.size() < keep) {
            heap.push_back(candidate);
            std::push_heap(heap.begin(), heap.end());
        } else if (candidate < heap.front()) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = candidate;
            std::push_heap(heap.begin(), heap.end());
        }
    }
    std::sort_heap(heap.begin(), heap.end());
    std::copy(heap.begin(), heap.end(), out);
    std::fill(out + heap.size(), out + k, Neighbor{});
}

std::vector<Neighbor> FlatIndex::search(const float* query, std::size_t k) const {
    std::vector<Neighbor> result(k);
    search_into(query, k, result.data());
    result.resize(std::min(k, size_));
    return result;
}

void FlatIndex::search_batch(const float* queries, std::size_t nq, std::size_t k, Neighbor* out,
                             std::size_t threads) const {
    parallel_for(0, nq, threads,
                 [&](std::size_t q) { search_into(queries + q * dim_, k, out + q * k); });
}

}
