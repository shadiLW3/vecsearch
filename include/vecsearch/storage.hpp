#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <vector>

#include "vecsearch/distance.hpp"
#include "vecsearch/quantizer.hpp"
#include "vecsearch/types.hpp"

namespace vecsearch {

class FloatStorage {
public:
    static constexpr std::uint8_t kKind = 0;

    FloatStorage() = default;
    FloatStorage(std::size_t dim, Metric metric);

    void resize(std::size_t capacity);
    void train(const float*, std::size_t) {}
    bool trained() const noexcept { return true; }

    void store(std::size_t id, const float* vector) noexcept;
    void prepare_query(const float* query, float* out) const noexcept;

    float query_distance(const float* prepared, std::size_t id) const noexcept {
        return fn_(prepared, data_.data() + id * dim_, dim_);
    }
    float pair_distance(std::size_t a, std::size_t b) const noexcept {
        return fn_(data_.data() + a * dim_, data_.data() + b * dim_, dim_);
    }
    void prefetch_vector(std::size_t id) const noexcept { prefetch(data_.data() + id * dim_); }

    const float* vector(std::size_t id) const noexcept { return data_.data() + id * dim_; }
    std::size_t bytes_per_vector() const noexcept { return dim_ * sizeof(float); }
    std::size_t memory_bytes() const noexcept { return data_.capacity() * sizeof(float); }

    void save(std::ostream& out, std::size_t count) const;
    void load(std::istream& in, std::size_t count);

private:
    std::size_t dim_ = 0;
    Metric metric_ = Metric::L2;
    DistanceFn fn_ = nullptr;
    std::vector<float> data_;
};

class Sq8Storage {
public:
    static constexpr std::uint8_t kKind = 1;

    Sq8Storage() = default;
    Sq8Storage(std::size_t dim, Metric metric);

    void resize(std::size_t capacity);
    void train(const float* data, std::size_t n);
    bool trained() const noexcept { return quantizer_.trained(); }

    void store(std::size_t id, const float* vector) noexcept;
    void prepare_query(const float* query, float* out) const noexcept;

    float query_distance(const float* prepared, std::size_t id) const noexcept {
        const std::uint8_t* code = codes_.data() + id * dim_;
        if (metric_ == Metric::L2) return quantizer_.l2_squared(prepared, code);
        return 1.0f - quantizer_.dot(prepared, code);
    }
    float pair_distance(std::size_t a, std::size_t b) const noexcept;
    void prefetch_vector(std::size_t id) const noexcept { prefetch(codes_.data() + id * dim_); }

    void reconstruct(std::size_t id, float* out) const noexcept;
    const ScalarQuantizer& quantizer() const noexcept { return quantizer_; }
    std::size_t bytes_per_vector() const noexcept { return dim_; }
    std::size_t memory_bytes() const noexcept {
        return codes_.capacity() + 2 * dim_ * sizeof(float);
    }

    void save(std::ostream& out, std::size_t count) const;
    void load(std::istream& in, std::size_t count);

private:
    std::size_t dim_ = 0;
    Metric metric_ = Metric::L2;
    ScalarQuantizer quantizer_;
    std::vector<std::uint8_t> codes_;
};

}
