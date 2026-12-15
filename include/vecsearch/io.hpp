#pragma once

#include <cstddef>
#include <filesystem>

#include "vecsearch/types.hpp"

namespace vecsearch {

Matrix read_fvecs(const std::filesystem::path& path, std::size_t max_rows = 0);
void write_fvecs(const std::filesystem::path& path, const Matrix& matrix);

IdMatrix read_ivecs(const std::filesystem::path& path, std::size_t max_rows = 0);
void write_ivecs(const std::filesystem::path& path, const IdMatrix& matrix);

}
