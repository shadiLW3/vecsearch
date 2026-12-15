#include <gtest/gtest.h>

#include <cmath>
#include <sstream>
#include <vector>

#include "test_util.hpp"
#include "vecsearch/quantizer.hpp"

using namespace vecsearch;

namespace {

TEST(ScalarQuantizer, ReconstructionErrorIsWithinHalfStep) {
    const Matrix data = fixtures::gaussian(500, 48, 21);
    ScalarQuantizer q(48);
    q.train(data.data(), data.rows);
    ASSERT_TRUE(q.trained());

    std::vector<std::uint8_t> code(48);
    std::vector<float> decoded(48);
    for (std::size_t r = 0; r < data.rows; ++r) {
        q.encode(data.row(r), code.data());
        q.decode(code.data(), decoded.data());
        for (std::size_t i = 0; i < 48; ++i) {
            EXPECT_LE(std::abs(decoded[i] - data.row(r)[i]), q.scales()[i] * 0.5f + 1e-5f);
        }
    }
}

TEST(ScalarQuantizer, ConstantDimensionDecodesExactly) {
    Matrix data(10, 2);
    for (std::size_t r = 0; r < 10; ++r) {
        data.row(r)[0] = 4.25f;
        data.row(r)[1] = static_cast<float>(r);
    }
    ScalarQuantizer q(2);
    q.train(data.data(), data.rows);
    std::uint8_t code[2];
    float decoded[2];
    q.encode(data.row(3), code);
    q.decode(code, decoded);
    EXPECT_FLOAT_EQ(decoded[0], 4.25f);
}

TEST(ScalarQuantizer, OutOfRangeValuesAreClamped) {
    Matrix data(2, 1);
    data.row(0)[0] = 0.0f;
    data.row(1)[0] = 1.0f;
    ScalarQuantizer q(1);
    q.train(data.data(), data.rows);
    const float low = -5.0f;
    const float high = 9.0f;
    std::uint8_t code = 0;
    q.encode(&low, &code);
    EXPECT_EQ(code, 0);
    q.encode(&high, &code);
    EXPECT_EQ(code, 255);
}

TEST(ScalarQuantizer, AsymmetricDistancesMatchDecodedVectors) {
    const Matrix data = fixtures::gaussian(200, 40, 4);
    const Matrix queries = fixtures::gaussian(5, 40, 8);
    ScalarQuantizer q(40);
    q.train(data.data(), data.rows);
    std::vector<std::uint8_t> code(40);
    std::vector<float> decoded(40);
    for (std::size_t r = 0; r < 20; ++r) {
        q.encode(data.row(r), code.data());
        q.decode(code.data(), decoded.data());
        const double l2 = fixtures::reference_distance(Metric::L2, queries.row(0), decoded.data(), 40);
        EXPECT_NEAR(q.l2_squared(queries.row(0), code.data()), l2, 1e-3 * std::max(1.0, l2));
        double ip = 0.0;
        for (std::size_t i = 0; i < 40; ++i) ip += queries.row(1)[i] * decoded[i];
        EXPECT_NEAR(q.dot(queries.row(1), code.data()), ip, 1e-3 * std::max(1.0, std::abs(ip)));
    }
}

TEST(ScalarQuantizer, SaveLoadRoundTrip) {
    const Matrix data = fixtures::gaussian(100, 12, 2);
    ScalarQuantizer q(12);
    q.train(data.data(), data.rows);
    std::stringstream stream;
    q.save(stream);
    ScalarQuantizer restored;
    restored.load(stream);
    EXPECT_TRUE(restored.trained());
    EXPECT_EQ(restored.offsets(), q.offsets());
    EXPECT_EQ(restored.scales(), q.scales());
}

TEST(ScalarQuantizer, RejectsEmptyTraining) {
    ScalarQuantizer q(4);
    EXPECT_THROW(q.train(nullptr, 0), std::invalid_argument);
    EXPECT_THROW(ScalarQuantizer(0), std::invalid_argument);
}

}
