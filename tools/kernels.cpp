#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "args.hpp"
#include "vecsearch/distance.hpp"

namespace {

using Clock = std::chrono::steady_clock;

template <class Fn>
double nanoseconds_per_call(Fn fn, const std::vector<float>& pool, std::size_t dim, std::size_t vectors,
                            std::size_t rounds) {
    volatile float sink = 0.0f;
    float acc = 0.0f;
    for (std::size_t i = 1; i < vectors; ++i) acc += fn(pool.data(), pool.data() + i * dim, dim);
    const auto start = Clock::now();
    for (std::size_t r = 0; r < rounds; ++r) {
        const float* q = pool.data() + (r % vectors) * dim;
        for (std::size_t i = 0; i < vectors; ++i) acc += fn(q, pool.data() + i * dim, dim);
    }
    const double elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    sink = acc;
    (void)sink;
    return elapsed / static_cast<double>(rounds * vectors);
}

}

int main(int argc, char** argv) {
    try {
        const vecsearch::cli::Args args(argc, argv);
        args.allow({"dims", "vectors", "rounds", "help"});
        if (args.has("help")) {
            std::cout << "vecsearch_kernels [--dims 32,128,384,768,1536] [--vectors 64] [--rounds 20000]\n";
            return 0;
        }
        const auto dims = args.sizes("dims", "32,128,384,768,1536");
        const std::size_t vectors = args.size("vectors", 64);
        const std::size_t rounds = args.size("rounds", 20000);

        std::cout << "dispatched backend: " << vecsearch::simd_backend() << "\n\n";
        std::cout << "| dim | l2 portable (ns) | l2 " << vecsearch::simd_backend() << " (ns) | speedup | dot portable (ns) | dot "
                  << vecsearch::simd_backend() << " (ns) | speedup |\n";
        std::cout << "|---:|---:|---:|---:|---:|---:|---:|\n";
        std::mt19937 rng(3);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (std::size_t dim : dims) {
            std::vector<float> pool(vectors * dim);
            for (float& v : pool) v = normal(rng);
            const double l2_ref = nanoseconds_per_call(vecsearch::l2_squared_scalar, pool, dim, vectors, rounds);
            const double l2_fast = nanoseconds_per_call(vecsearch::l2_squared, pool, dim, vectors, rounds);
            const double dot_ref = nanoseconds_per_call(vecsearch::dot_scalar, pool, dim, vectors, rounds);
            const double dot_fast = nanoseconds_per_call(vecsearch::dot, pool, dim, vectors, rounds);
            std::cout << std::fixed << "| " << dim << " | " << std::setprecision(1) << l2_ref << " | " << l2_fast
                      << " | " << std::setprecision(2) << l2_ref / l2_fast << "x | " << std::setprecision(1)
                      << dot_ref << " | " << dot_fast << " | " << std::setprecision(2) << dot_ref / dot_fast
                      << "x |\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
