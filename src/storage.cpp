#include "vecsearch/storage.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "binary_io.hpp"

namespace vecsearch {

namespace {

std::vector<float>& scratch(std::size_t dim) {
    thread_local std::vector<float> buffer;
    if (buffer.size() < dim) buffer.resize(dim);
    return buffer;
}

}

FloatStorage::FloatStorage(std::size_t dim, Metric metric)
    : dim_(dim), metric_(metric), fn_(distance_function(metric)) {
    if (dim == 0) throw std::invalid_argument("dimension must be positive");
}

void FloatStorage::resize(std::size_t capacity) { data_.resize(capacity * dim_); }

void FloatStorage::store(std::size_t id, const float* vector) noexcept {
    float* slot = data_.data() + id * dim_;
    std::copy(vector, vector + dim_, slot);
    if (uses_normalized_vectors(metric_)) normalize(slot, dim_);
}

void FloatStorage::prepare_query(const float* query, float* out) const noexcept {
    std::copy(query, query + dim_, out);
    if (uses_normalized_vectors(metric_)) normalize(out, dim_);
}

void FloatStorage::save(std::ostream& out, std::size_t count) const {
    detail::write_array(out, data_.data(), count * dim_);
}

void FloatStorage::load(std::istream& in, std::size_t count) {
    detail::read_array(in, data_.data(), count * dim_);
}

Sq8Storage::Sq8Storage(std::size_t dim, Metric metric)
    : dim_(dim), metric_(metric), quantizer_(dim) {}

void Sq8Storage::resize(std::size_t capacity) { codes_.resize(capacity * dim_); }

void Sq8Storage::train(const float* data, std::size_t n) {
    if (n == 0) throw std::invalid_argument("cannot train quantizer on zero vectors");
    ScalarQuantizer fresh(dim_);
    std::vector<float> row(dim_);
    for (std::size_t r = 0; r < n; ++r) {
        prepare_query(data + r * dim_, row.data());
        fresh.observe(row.data());
    }
    fresh.finalize();
    quantizer_ = std::move(fresh);
}

void Sq8Storage::store(std::size_t id, const float* vector) noexcept {
    auto& buffer = scratch(dim_);
    prepare_query(vector, buffer.data());
    quantizer_.encode(buffer.data(), codes_.data() + id * dim_);
}

void Sq8Storage::prepare_query(const float* query, float* out) const noexcept {
    std::copy(query, query + dim_, out);
    if (uses_normalized_vectors(metric_)) normalize(out, dim_);
}

float Sq8Storage::pair_distance(std::size_t a, std::size_t b) const noexcept {
    auto& buffer = scratch(dim_);
    reconstruct(a, buffer.data());
    return query_distance(buffer.data(), b);
}

void Sq8Storage::reconstruct(std::size_t id, float* out) const noexcept {
    quantizer_.decode(codes_.data() + id * dim_, out);
}

void Sq8Storage::save(std::ostream& out, std::size_t count) const {
    quantizer_.save(out);
    detail::write_array(out, codes_.data(), count * dim_);
}

void Sq8Storage::load(std::istream& in, std::size_t count) {
    quantizer_.load(in);
    if (quantizer_.dim() != dim_) throw std::runtime_error("quantizer dimension mismatch");
    detail::read_array(in, codes_.data(), count * dim_);
}

}
