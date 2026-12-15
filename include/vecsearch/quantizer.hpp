#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <vector>

namespace vecsearch {

class ScalarQuantizer {
public:
    ScalarQuantizer() = default;
    explicit ScalarQuantizer(std::size_t dim);

    void train(const float* data, std::size_t n);
    void observe(const float* vector) noexcept;
    void finalize();

    bool trained() const noexcept { return trained_; }
    std::size_t dim() const noexcept { return dim_; }

    void encode(const float* vector, std::uint8_t* code) const noexcept;
    void decode(const std::uint8_t* code, float* vector) const noexcept;

    float l2_squared(const float* query, const std::uint8_t* code) const noexcept;
    float dot(const float* query, const std::uint8_t* code) const noexcept;

    const std::vector<float>& offsets() const noexcept { return offset_; }
    const std::vector<float>& scales() const noexcept { return scale_; }

    void save(std::ostream& out) const;
    void load(std::istream& in);

private:
    std::size_t dim_ = 0;
    std::vector<float> offset_;
    std::vector<float> scale_;
    std::vector<float> upper_;
    bool trained_ = false;
};

}
