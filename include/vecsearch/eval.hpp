#pragma once

#include <cstddef>

#include "vecsearch/types.hpp"

namespace vecsearch {

double recall_at_k(const Neighbor* results, std::size_t nq, std::size_t k, const IdMatrix& truth);

IdMatrix to_ids(const Neighbor* results, std::size_t nq, std::size_t k);

}
