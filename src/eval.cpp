#include "vecsearch/eval.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace vecsearch {

double recall_at_k(const Neighbor* results, std::size_t nq, std::size_t k, const IdMatrix& truth) {
    if (truth.rows < nq) throw std::invalid_argument("ground truth has fewer rows than queries");
    if (truth.cols < k) throw std::invalid_argument("ground truth has fewer columns than k");
    if (nq == 0 || k == 0) return 0.0;

    std::size_t hits = 0;
    std::unordered_set<std::uint32_t> expected;
    for (std::size_t q = 0; q < nq; ++q) {
        expected.clear();
        expected.insert(truth.row(q), truth.row(q) + k);
        for (std::size_t j = 0; j < k; ++j) {
            if (expected.count(results[q * k + j].id) != 0) ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(nq * k);
}

IdMatrix to_ids(const Neighbor* results, std::size_t nq, std::size_t k) {
    IdMatrix ids(nq, k);
    for (std::size_t i = 0; i < nq * k; ++i) ids.values[i] = results[i].id;
    return ids;
}

}
