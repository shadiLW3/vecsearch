#pragma once

#include <cstddef>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vecsearch::cli {

class Args {
public:
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string token = argv[i];
            if (token.rfind("--", 0) != 0) throw std::invalid_argument("unexpected argument: " + token);
            const std::string key = token.substr(2);
            if (i + 1 < argc && std::string_view(argv[i + 1]).rfind("--", 0) != 0) {
                values_[key] = argv[++i];
            } else {
                values_[key] = "true";
            }
        }
    }

    void allow(std::initializer_list<std::string_view> keys) const {
        const std::set<std::string_view> known(keys);
        for (const auto& [key, value] : values_) {
            if (known.count(key) == 0) throw std::invalid_argument("unknown option --" + key);
        }
    }

    bool has(const std::string& key) const { return values_.count(key) != 0; }

    std::string text(const std::string& key, const std::string& fallback = {}) const {
        const auto it = values_.find(key);
        return it == values_.end() ? fallback : it->second;
    }

    std::string required(const std::string& key) const {
        if (!has(key)) throw std::invalid_argument("missing required option --" + key);
        return values_.at(key);
    }

    std::size_t size(const std::string& key, std::size_t fallback) const {
        return has(key) ? static_cast<std::size_t>(std::stoull(values_.at(key))) : fallback;
    }

    double real(const std::string& key, double fallback) const {
        return has(key) ? std::stod(values_.at(key)) : fallback;
    }

    std::vector<std::size_t> sizes(const std::string& key, const std::string& fallback) const {
        std::vector<std::size_t> out;
        std::stringstream stream(text(key, fallback));
        std::string item;
        while (std::getline(stream, item, ',')) {
            if (!item.empty()) out.push_back(static_cast<std::size_t>(std::stoull(item)));
        }
        return out;
    }

private:
    std::map<std::string, std::string> values_;
};

}
