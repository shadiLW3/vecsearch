#include <iostream>
#include <random>
#include <vector>

#include "vecsearch/vecsearch.hpp"

int main() {
    constexpr std::size_t dim = 64;
    constexpr std::size_t n = 20000;

    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> data(n * dim);
    for (float& v : data) v = normal(rng);

    vecsearch::HnswIndex index(dim, vecsearch::Metric::Cosine, n, {.m = 16, .ef_construction = 200});
    index.add_batch(data.data(), n);

    const float* query = data.data() + 1234 * dim;
    for (const vecsearch::Neighbor& hit : index.search(query, 5, 64)) {
        std::cout << "id " << hit.id << "  distance " << hit.distance << '\n';
    }

    index.save("quickstart.vsi");
    const auto restored = vecsearch::HnswIndex::load("quickstart.vsi");
    std::cout << "restored " << restored.size() << " vectors, simd backend " << vecsearch::simd_backend() << '\n';
    return 0;
}
