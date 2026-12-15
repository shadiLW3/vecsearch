#include "vecsearch/io.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

namespace vecsearch {

namespace {

template <class T, class Out>
Out read_vecs(const std::filesystem::path& path, std::size_t max_rows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    in.seekg(0, std::ios::end);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    if (bytes == 0) return Out{};

    std::int32_t dim = 0;
    in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if (!in || dim <= 0) throw std::runtime_error("invalid vector file " + path.string());
    const std::size_t record = sizeof(std::int32_t) + static_cast<std::size_t>(dim) * sizeof(T);
    if (bytes % record != 0) throw std::runtime_error("truncated vector file " + path.string());

    std::size_t rows = bytes / record;
    if (max_rows != 0 && max_rows < rows) rows = max_rows;

    Out out(rows, static_cast<std::size_t>(dim));
    in.seekg(0, std::ios::beg);
    for (std::size_t r = 0; r < rows; ++r) {
        std::int32_t d = 0;
        in.read(reinterpret_cast<char*>(&d), sizeof(d));
        if (d != dim) throw std::runtime_error("inconsistent dimension in " + path.string());
        in.read(reinterpret_cast<char*>(out.row(r)), static_cast<std::streamsize>(out.cols * sizeof(T)));
        if (!in) throw std::runtime_error("read failed for " + path.string());
    }
    return out;
}

template <class Matrixish>
void write_vecs(const std::filesystem::path& path, const Matrixish& matrix) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open " + path.string());
    const auto dim = static_cast<std::int32_t>(matrix.cols);
    for (std::size_t r = 0; r < matrix.rows; ++r) {
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(matrix.row(r)),
                  static_cast<std::streamsize>(matrix.cols * sizeof(matrix.values[0])));
    }
    if (!out) throw std::runtime_error("write failed for " + path.string());
}

}

Matrix read_fvecs(const std::filesystem::path& path, std::size_t max_rows) {
    return read_vecs<float, Matrix>(path, max_rows);
}

void write_fvecs(const std::filesystem::path& path, const Matrix& matrix) { write_vecs(path, matrix); }

IdMatrix read_ivecs(const std::filesystem::path& path, std::size_t max_rows) {
    return read_vecs<std::uint32_t, IdMatrix>(path, max_rows);
}

void write_ivecs(const std::filesystem::path& path, const IdMatrix& matrix) { write_vecs(path, matrix); }

}
