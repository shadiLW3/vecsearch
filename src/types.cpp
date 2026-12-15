#include <stdexcept>
#include <string>

#include "vecsearch/types.hpp"

namespace vecsearch {

std::string_view metric_name(Metric metric) noexcept {
    switch (metric) {
        case Metric::L2:
            return "l2";
        case Metric::InnerProduct:
            return "ip";
        case Metric::Cosine:
            return "cosine";
    }
    return "unknown";
}

Metric parse_metric(std::string_view name) {
    if (name == "l2" || name == "euclidean") return Metric::L2;
    if (name == "ip" || name == "dot" || name == "inner_product") return Metric::InnerProduct;
    if (name == "cosine" || name == "angular") return Metric::Cosine;
    throw std::invalid_argument("unknown metric: " + std::string(name));
}

}
