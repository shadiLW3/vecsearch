#include "vecsearch/quantizer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "binary_io.hpp"
#include "vecsearch/distance.hpp"

namespace vecsearch {

ScalarQuantizer::ScalarQuantizer(std::size_t dim)
    : dim_(dim),
      offset_(dim, std::numeric_limits<float>::infinity()),
      scale_(dim, 0.0f),
      upper_(dim, -std::numeric_limits<float>::infinity()) {
    if (dim == 0) throw std::invalid_argument("dimension must be positive");
}

void ScalarQuantizer::train(const float* data, std::size_t n) {
    if (n == 0) throw std::invalid_argument("cannot train quantizer on zero vectors");
    std::fill(offset_.begin(), offset_.end(), std::numeric_limits<float>::infinity());
    upper_.assign(dim_, -std::numeric_limits<float>::infinity());
    trained_ = false;
    for (std::size_t r = 0; r < n; ++r) observe(data + r * dim_);
    finalize();
}

void ScalarQuantizer::observe(const float* vector) noexcept {
    for (std::size_t i = 0; i < dim_; ++i) {
        offset_[i] = std::min(offset_[i], vector[i]);
        upper_[i] = std::max(upper_[i], vector[i]);
    }
}

void ScalarQuantizer::finalize() {
    if (upper_.size() != dim_) throw std::logic_error("quantizer has no observations");
    for (std::size_t i = 0; i < dim_; ++i) {
        if (!std::isfinite(offset_[i]) || !std::isfinite(upper_[i])) {
            throw std::logic_error("quantizer has no observations");
        }
        const float range = upper_[i] - offset_[i];
        scale_[i] = range > 0.0f ? range / 255.0f : 1.0f;
    }
    upper_.clear();
    upper_.shrink_to_fit();
    trained_ = true;
}

void ScalarQuantizer::encode(const float* vector, std::uint8_t* code) const noexcept {
    for (std::size_t i = 0; i < dim_; ++i) {
        const float t = std::nearbyint((vector[i] - offset_[i]) / scale_[i]);
        code[i] = static_cast<std::uint8_t>(std::clamp(t, 0.0f, 255.0f));
    }
}

void ScalarQuantizer::decode(const std::uint8_t* code, float* vector) const noexcept {
    for (std::size_t i = 0; i < dim_; ++i) {
        vector[i] = offset_[i] + static_cast<float>(code[i]) * scale_[i];
    }
}

float ScalarQuantizer::l2_squared(const float* query, const std::uint8_t* code) const noexcept {
    return sq8_l2_squared(query, code, offset_.data(), scale_.data(), dim_);
}

float ScalarQuantizer::dot(const float* query, const std::uint8_t* code) const noexcept {
    return sq8_dot(query, code, offset_.data(), scale_.data(), dim_);
}

void ScalarQuantizer::save(std::ostream& out) const {
    detail::write_pod<std::uint64_t>(out, dim_);
    detail::write_pod<std::uint8_t>(out, trained_ ? 1 : 0);
    detail::write_array(out, offset_.data(), dim_);
    detail::write_array(out, scale_.data(), dim_);
}

void ScalarQuantizer::load(std::istream& in) {
    dim_ = static_cast<std::size_t>(detail::read_pod<std::uint64_t>(in));
    trained_ = detail::read_pod<std::uint8_t>(in) != 0;
    offset_.resize(dim_);
    scale_.resize(dim_);
    upper_.clear();
    detail::read_array(in, offset_.data(), dim_);
    detail::read_array(in, scale_.data(), dim_);
}

}
