#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "args.hpp"
#include "vecsearch/io.hpp"
#include "vecsearch/parallel.hpp"

namespace {

using vecsearch::Matrix;

constexpr const char* kUsage = R"(vecsearch_gen: synthetic embedding-like datasets in .fvecs format

Vectors are drawn from a mixture of Gaussians in a low-dimensional latent space
and projected into the output dimension with a fixed random linear map plus
isotropic noise, which gives them clustered, low intrinsic dimension structure.

options:
  --out PREFIX       writes PREFIX_base.fvecs and PREFIX_query.fvecs (required)
  --n N              base vectors (default 100000)
  --queries Q        query vectors (default 1000)
  --dim D            output dimension (default 128)
  --latent R         latent dimension (default 32)
  --clusters C       mixture components (default 256)
  --spread S         spread of cluster centers relative to cluster width (default 2.0)
  --noise E          ambient noise standard deviation (default 0.1)
  --seed S           random seed (default 1)
  --threads T        worker threads, 0 for all cores (default 0)
)";

struct Generator {
    std::size_t dim;
    std::size_t latent;
    std::size_t clusters;
    float noise;
    std::uint64_t seed;
    Matrix centers;
    Matrix projection;

    Generator(std::size_t dim_, std::size_t latent_, std::size_t clusters_, float spread, float noise_,
              std::uint64_t seed_)
        : dim(dim_), latent(latent_), clusters(clusters_), noise(noise_), seed(seed_),
          centers(clusters_, latent_), projection(dim_, latent_) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> center_dist(0.0f, spread);
        for (float& v : centers.values) v = center_dist(rng);
        std::normal_distribution<float> proj_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(latent)));
        for (float& v : projection.values) v = proj_dist(rng);
    }

    void fill(Matrix& out, std::uint64_t stream, std::size_t threads) const {
        vecsearch::parallel_for(0, out.rows, threads, [&](std::size_t r) {
            std::mt19937_64 rng(seed * 0x9e3779b97f4a7c15ULL + stream * 0x100000001b3ULL + r);
            std::uniform_int_distribution<std::size_t> pick(0, clusters - 1);
            std::normal_distribution<float> unit(0.0f, 1.0f);
            std::vector<float> z(latent);
            const float* c = centers.row(pick(rng));
            for (std::size_t j = 0; j < latent; ++j) z[j] = c[j] + unit(rng);
            float* x = out.row(r);
            for (std::size_t i = 0; i < dim; ++i) {
                const float* a = projection.row(i);
                float acc = 0.0f;
                for (std::size_t j = 0; j < latent; ++j) acc += a[j] * z[j];
                x[i] = acc + noise * unit(rng);
            }
        });
    }
};

}

int main(int argc, char** argv) {
    try {
        const vecsearch::cli::Args args(argc, argv);
        if (args.has("help") || !args.has("out")) {
            std::cout << kUsage;
            return args.has("help") ? 0 : 1;
        }
        args.allow({"out", "n", "queries", "dim", "latent", "clusters", "spread", "noise", "seed",
                    "threads", "help"});

        const std::string prefix = args.required("out");
        const std::size_t n = args.size("n", 100000);
        const std::size_t nq = args.size("queries", 1000);
        const std::size_t dim = args.size("dim", 128);
        const std::size_t threads = args.size("threads", 0);
        const Generator gen(dim, args.size("latent", 32), args.size("clusters", 256),
                            static_cast<float>(args.real("spread", 2.0)),
                            static_cast<float>(args.real("noise", 0.1)), args.size("seed", 1));

        Matrix base(n, dim);
        gen.fill(base, 1, threads);
        vecsearch::write_fvecs(prefix + "_base.fvecs", base);

        Matrix queries(nq, dim);
        gen.fill(queries, 2, threads);
        vecsearch::write_fvecs(prefix + "_query.fvecs", queries);

        std::cout << "wrote " << n << " base and " << nq << " query vectors of dimension " << dim
                  << " to " << prefix << "_{base,query}.fvecs\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
