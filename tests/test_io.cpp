#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "test_util.hpp"
#include "vecsearch/io.hpp"

using namespace vecsearch;

namespace {

std::filesystem::path temp_path(const std::string& name) {
    return std::filesystem::temp_directory_path() /
           (name + "_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()));
}

TEST(Io, FvecsRoundTrip) {
    const Matrix m = fixtures::gaussian(37, 13, 1);
    const auto path = temp_path("vecsearch_io.fvecs");
    write_fvecs(path, m);
    const Matrix back = read_fvecs(path);
    EXPECT_EQ(back.rows, m.rows);
    EXPECT_EQ(back.cols, m.cols);
    EXPECT_EQ(back.values, m.values);
    const Matrix head = read_fvecs(path, 5);
    EXPECT_EQ(head.rows, 5u);
    EXPECT_EQ(head.row(4)[12], m.row(4)[12]);
    std::filesystem::remove(path);
}

TEST(Io, IvecsRoundTrip) {
    IdMatrix ids(4, 3);
    for (std::size_t i = 0; i < ids.values.size(); ++i) ids.values[i] = static_cast<std::uint32_t>(i * 7);
    const auto path = temp_path("vecsearch_io.ivecs");
    write_ivecs(path, ids);
    const IdMatrix back = read_ivecs(path);
    EXPECT_EQ(back.rows, 4u);
    EXPECT_EQ(back.cols, 3u);
    EXPECT_EQ(back.values, ids.values);
    std::filesystem::remove(path);
}

TEST(Io, ReportsMissingAndTruncatedFiles) {
    EXPECT_THROW(read_fvecs(temp_path("vecsearch_missing.fvecs")), std::runtime_error);
    const auto path = temp_path("vecsearch_truncated.fvecs");
    {
        std::ofstream out(path, std::ios::binary);
        const std::int32_t dim = 4;
        const float values[3] = {1, 2, 3};
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(values), sizeof(values));
    }
    EXPECT_THROW(read_fvecs(path), std::runtime_error);
    std::filesystem::remove(path);
}

}
