#include "vecsearch/hnsw.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>

#include "binary_io.hpp"
#include "vecsearch/parallel.hpp"

namespace vecsearch {

namespace {

constexpr char kMagic[8] = {'V', 'S', 'H', 'N', 'S', 'W', '0', '1'};
constexpr std::uint32_t kFormatVersion = 1;
constexpr int kLevelCap = 31;

}

template <class Storage>
class BasicHnsw<Storage>::VisitedList {
public:
    explicit VisitedList(std::size_t n) : marks_(n, 0) {}

    void reset() noexcept {
        ++tag_;
        if (tag_ == 0) {
            std::fill(marks_.begin(), marks_.end(), 0);
            tag_ = 1;
        }
    }

    bool visit(std::uint32_t id) noexcept {
        if (marks_[id] == tag_) return true;
        marks_[id] = tag_;
        return false;
    }

private:
    std::vector<std::uint16_t> marks_;
    std::uint16_t tag_ = 0;
};

template <class Storage>
struct BasicHnsw<Storage>::Sync {
    Sync(std::size_t capacity_, std::uint64_t seed)
        : node_locks(new std::mutex[capacity_]), rng(seed), capacity(capacity_) {}

    std::unique_ptr<VisitedList> acquire() {
        {
            std::lock_guard guard(pool_lock);
            if (!pool.empty()) {
                auto list = std::move(pool.back());
                pool.pop_back();
                return list;
            }
        }
        return std::make_unique<VisitedList>(capacity);
    }

    void release(std::unique_ptr<VisitedList> list) noexcept {
        try {
            std::lock_guard guard(pool_lock);
            pool.push_back(std::move(list));
        } catch (...) {
        }
    }

    class Lease {
    public:
        explicit Lease(Sync& sync) : sync_(sync), list_(sync.acquire()) {}
        ~Lease() { sync_.release(std::move(list_)); }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        VisitedList& get() noexcept { return *list_; }

    private:
        Sync& sync_;
        std::unique_ptr<VisitedList> list_;
    };

    std::mutex global;
    std::unique_ptr<std::mutex[]> node_locks;
    std::atomic<std::size_t> count{0};
    std::mutex rng_lock;
    std::mt19937_64 rng;
    std::mutex pool_lock;
    std::vector<std::unique_ptr<VisitedList>> pool;
    std::size_t capacity;
};

template <class Storage>
BasicHnsw<Storage>::BasicHnsw(std::size_t dim, Metric metric, std::size_t capacity, HnswParams params)
    : dim_(dim), capacity_(capacity), metric_(metric), params_(params) {
    if (dim == 0) throw std::invalid_argument("dimension must be positive");
    if (capacity == 0) throw std::invalid_argument("capacity must be positive");
    if (capacity >= kInvalidId) throw std::invalid_argument("capacity exceeds 32-bit id space");
    if (params_.m < 2) throw std::invalid_argument("m must be at least 2");
    params_.ef_construction = std::max(params_.ef_construction, params_.m);
    m0_ = 2 * params_.m;
    level_mult_ = 1.0 / std::log(static_cast<double>(params_.m));

    storage_ = Storage(dim, metric);
    storage_.resize(capacity);
    level0_.assign(capacity * (m0_ + 1), 0);
    upper_.resize(capacity);
    levels_.assign(capacity, 0);
    sync_ = std::make_unique<Sync>(capacity, params_.seed);
}

template <class Storage>
BasicHnsw<Storage>::~BasicHnsw() = default;

template <class Storage>
BasicHnsw<Storage>::BasicHnsw(BasicHnsw&&) noexcept = default;

template <class Storage>
BasicHnsw<Storage>& BasicHnsw<Storage>::operator=(BasicHnsw&&) noexcept = default;

template <class Storage>
std::size_t BasicHnsw<Storage>::size() const noexcept {
    return sync_ ? sync_->count.load(std::memory_order_acquire) : 0;
}

template <class Storage>
std::uint32_t* BasicHnsw<Storage>::links(std::uint32_t id, int level) noexcept {
    if (level == 0) return level0_.data() + static_cast<std::size_t>(id) * (m0_ + 1);
    return upper_[id].data() + static_cast<std::size_t>(level - 1) * (params_.m + 1);
}

template <class Storage>
const std::uint32_t* BasicHnsw<Storage>::links(std::uint32_t id, int level) const noexcept {
    if (level == 0) return level0_.data() + static_cast<std::size_t>(id) * (m0_ + 1);
    return upper_[id].data() + static_cast<std::size_t>(level - 1) * (params_.m + 1);
}

template <class Storage>
int BasicHnsw<Storage>::random_level() {
    double u = 0.0;
    {
        std::lock_guard guard(sync_->rng_lock);
        u = std::uniform_real_distribution<double>(0.0, 1.0)(sync_->rng);
    }
    const double level = -std::log(1.0 - u) * level_mult_;
    return static_cast<int>(std::min(level, static_cast<double>(kLevelCap)));
}

template <class Storage>
void BasicHnsw<Storage>::train(const float* data, std::size_t n) {
    if (size() != 0) throw std::logic_error("cannot train a non-empty index");
    storage_.train(data, n);
}

template <class Storage>
Neighbor BasicHnsw<Storage>::greedy_descend(const float* query, Neighbor current, int from_level,
                                            int to_level, bool locked) const {
    for (int level = from_level; level >= to_level; --level) {
        bool changed = true;
        while (changed) {
            changed = false;
            std::unique_lock<std::mutex> guard;
            if (locked) guard = std::unique_lock<std::mutex>(sync_->node_locks[current.id]);
            const std::uint32_t* list = links(current.id, level);
            const std::uint32_t count = list[0];
            for (std::uint32_t j = 1; j <= count; ++j) {
                const std::uint32_t candidate = list[j];
                const float d = storage_.query_distance(query, candidate);
                if (d < current.distance) {
                    current = Neighbor{candidate, d};
                    changed = true;
                }
            }
        }
    }
    return current;
}

template <class Storage>
template <bool Locked>
std::vector<Neighbor> BasicHnsw<Storage>::search_layer(const float* query, Neighbor entry, std::size_t ef,
                                                       int level, VisitedList& visited) const {
    visited.reset();
    std::vector<Neighbor> candidates;
    std::vector<Neighbor> top;
    candidates.reserve(ef * 2);
    top.reserve(ef + 1);
    std::vector<std::uint32_t> local;
    if constexpr (Locked) local.resize(m0_ + 1);

    candidates.push_back(entry);
    top.push_back(entry);
    visited.visit(entry.id);
    float bound = entry.distance;

    while (!candidates.empty()) {
        std::pop_heap(candidates.begin(), candidates.end(), std::greater<>{});
        const Neighbor current = candidates.back();
        candidates.pop_back();
        if (current.distance > bound && top.size() >= ef) break;

        const std::uint32_t* list = nullptr;
        if constexpr (Locked) {
            std::lock_guard guard(sync_->node_locks[current.id]);
            const std::uint32_t* source = links(current.id, level);
            std::copy(source, source + source[0] + 1, local.begin());
            list = local.data();
        } else {
            list = links(current.id, level);
        }

        const std::uint32_t count = list[0];
        if (count > 0) storage_.prefetch_vector(list[1]);
        for (std::uint32_t j = 1; j <= count; ++j) {
            const std::uint32_t neighbor = list[j];
            if (j < count) storage_.prefetch_vector(list[j + 1]);
            if (visited.visit(neighbor)) continue;
            const float d = storage_.query_distance(query, neighbor);
            if (top.size() < ef || d < bound) {
                candidates.push_back(Neighbor{neighbor, d});
                std::push_heap(candidates.begin(), candidates.end(), std::greater<>{});
                top.push_back(Neighbor{neighbor, d});
                std::push_heap(top.begin(), top.end());
                if (top.size() > ef) {
                    std::pop_heap(top.begin(), top.end());
                    top.pop_back();
                }
                bound = top.front().distance;
            }
        }
    }
    std::sort_heap(top.begin(), top.end());
    return top;
}

template <class Storage>
std::vector<Neighbor> BasicHnsw<Storage>::select_neighbors(const std::vector<Neighbor>& candidates,
                                                           std::size_t limit) const {
    if (candidates.size() <= limit) return candidates;
    std::vector<Neighbor> chosen;
    chosen.reserve(limit);
    for (const Neighbor& candidate : candidates) {
        if (chosen.size() >= limit) break;
        bool keep = true;
        for (const Neighbor& kept : chosen) {
            if (storage_.pair_distance(candidate.id, kept.id) < candidate.distance) {
                keep = false;
                break;
            }
        }
        if (keep) chosen.push_back(candidate);
    }
    return chosen;
}

template <class Storage>
Neighbor BasicHnsw<Storage>::connect(std::uint32_t id, const std::vector<Neighbor>& candidates, int level) {
    const std::size_t limit = level == 0 ? m0_ : params_.m;
    const std::vector<Neighbor> chosen = select_neighbors(candidates, params_.m);

    {
        std::lock_guard guard(sync_->node_locks[id]);
        std::uint32_t* list = links(id, level);
        list[0] = static_cast<std::uint32_t>(chosen.size());
        for (std::size_t i = 0; i < chosen.size(); ++i) list[i + 1] = chosen[i].id;
    }

    std::vector<Neighbor> pool;
    for (const Neighbor& target : chosen) {
        std::lock_guard guard(sync_->node_locks[target.id]);
        std::uint32_t* list = links(target.id, level);
        const std::uint32_t count = list[0];
        if (std::find(list + 1, list + 1 + count, id) != list + 1 + count) continue;
        if (count < limit) {
            list[count + 1] = id;
            list[0] = count + 1;
            continue;
        }
        pool.clear();
        pool.push_back(Neighbor{id, target.distance});
        for (std::uint32_t j = 1; j <= count; ++j) {
            pool.push_back(Neighbor{list[j], storage_.pair_distance(target.id, list[j])});
        }
        std::sort(pool.begin(), pool.end());
        const std::vector<Neighbor> kept = select_neighbors(pool, limit);
        list[0] = static_cast<std::uint32_t>(kept.size());
        for (std::size_t i = 0; i < kept.size(); ++i) list[i + 1] = kept[i].id;
    }
    return candidates.front();
}

template <class Storage>
std::uint32_t BasicHnsw<Storage>::add(const float* vector) {
    if (!storage_.trained()) throw std::logic_error("index must be trained before adding vectors");
    Sync& sync = *sync_;

    std::size_t slot = sync.count.load(std::memory_order_relaxed);
    do {
        if (slot >= capacity_) throw std::length_error("index capacity exhausted");
    } while (!sync.count.compare_exchange_weak(slot, slot + 1, std::memory_order_acq_rel));

    const auto id = static_cast<std::uint32_t>(slot);
    const int level = random_level();
    levels_[id] = static_cast<std::uint8_t>(level);
    if (level > 0) upper_[id].assign(static_cast<std::size_t>(level) * (params_.m + 1), 0);
    storage_.store(id, vector);

    std::vector<float> query(dim_);
    storage_.prepare_query(vector, query.data());

    std::unique_lock global(sync.global);
    const int top_level = max_level_;
    const std::uint32_t entry = entry_point_;
    if (entry == kInvalidId) {
        entry_point_ = id;
        max_level_ = level;
        return id;
    }
    if (level <= top_level) global.unlock();

    Neighbor current{entry, storage_.query_distance(query.data(), entry)};
    if (level < top_level) current = greedy_descend(query.data(), current, top_level, level + 1, true);

    typename Sync::Lease visited(sync);
    for (int lc = std::min(level, top_level); lc >= 0; --lc) {
        const auto candidates =
            search_layer<true>(query.data(), current, params_.ef_construction, lc, visited.get());
        current = connect(id, candidates, lc);
    }

    if (level > top_level) {
        entry_point_ = id;
        max_level_ = level;
    }
    return id;
}

template <class Storage>
void BasicHnsw<Storage>::add_batch(const float* data, std::size_t n, std::size_t threads) {
    if (n == 0) return;
    if (size() + n > capacity_) throw std::length_error("batch exceeds index capacity");
    if (size() == 0) {
        add(data);
        parallel_for(1, n, threads, [&](std::size_t i) { add(data + i * dim_); });
    } else {
        parallel_for(0, n, threads, [&](std::size_t i) { add(data + i * dim_); });
    }
}

template <class Storage>
std::vector<Neighbor> BasicHnsw<Storage>::search(const float* query, std::size_t k, std::size_t ef) const {
    if (k == 0 || entry_point_ == kInvalidId) return {};
    std::vector<float> prepared(dim_);
    storage_.prepare_query(query, prepared.data());

    Neighbor current{entry_point_, storage_.query_distance(prepared.data(), entry_point_)};
    current = greedy_descend(prepared.data(), current, max_level_, 1, false);

    typename Sync::Lease visited(*sync_);
    std::vector<Neighbor> result =
        search_layer<false>(prepared.data(), current, std::max(ef, k), 0, visited.get());
    if (result.size() > k) result.resize(k);
    return result;
}

template <class Storage>
void BasicHnsw<Storage>::search_batch(const float* queries, std::size_t nq, std::size_t k, std::size_t ef,
                                      Neighbor* out, std::size_t threads) const {
    parallel_for(0, nq, threads, [&](std::size_t q) {
        const std::vector<Neighbor> found = search(queries + q * dim_, k, ef);
        Neighbor* row = out + q * k;
        std::copy(found.begin(), found.end(), row);
        std::fill(row + found.size(), row + k, Neighbor{});
    });
}

template <class Storage>
std::vector<std::uint32_t> BasicHnsw<Storage>::neighbors(std::uint32_t id, int level) const {
    if (id >= size()) throw std::out_of_range("node id out of range");
    if (level < 0 || level > levels_[id]) throw std::out_of_range("node has no such level");
    const std::uint32_t* list = links(id, level);
    return std::vector<std::uint32_t>(list + 1, list + 1 + list[0]);
}

template <class Storage>
std::size_t BasicHnsw<Storage>::memory_bytes() const noexcept {
    std::size_t bytes = storage_.memory_bytes();
    bytes += level0_.capacity() * sizeof(std::uint32_t);
    bytes += levels_.capacity();
    bytes += upper_.capacity() * sizeof(std::vector<std::uint32_t>);
    for (const auto& list : upper_) bytes += list.capacity() * sizeof(std::uint32_t);
    return bytes;
}

template <class Storage>
HnswStats BasicHnsw<Storage>::stats() const {
    HnswStats result;
    result.nodes = size();
    result.max_level = max_level_;
    result.memory_bytes = memory_bytes();
    std::size_t edges = 0;
    for (std::size_t i = 0; i < result.nodes; ++i) edges += level0_[i * (m0_ + 1)];
    result.mean_level0_degree =
        result.nodes == 0 ? 0.0 : static_cast<double>(edges) / static_cast<double>(result.nodes);
    return result;
}

template <class Storage>
void BasicHnsw<Storage>::save(const std::filesystem::path& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open " + path.string());
    const std::size_t count = size();

    out.write(kMagic, sizeof(kMagic));
    detail::write_pod<std::uint32_t>(out, kFormatVersion);
    detail::write_pod<std::uint8_t>(out, Storage::kKind);
    detail::write_pod<std::uint8_t>(out, static_cast<std::uint8_t>(metric_));
    detail::write_pod<std::uint64_t>(out, dim_);
    detail::write_pod<std::uint64_t>(out, capacity_);
    detail::write_pod<std::uint64_t>(out, count);
    detail::write_pod<std::uint64_t>(out, params_.m);
    detail::write_pod<std::uint64_t>(out, params_.ef_construction);
    detail::write_pod<std::uint64_t>(out, params_.seed);
    detail::write_pod<std::int32_t>(out, max_level_);
    detail::write_pod<std::uint32_t>(out, entry_point_);

    detail::write_array(out, levels_.data(), count);
    detail::write_array(out, level0_.data(), count * (m0_ + 1));
    for (std::size_t i = 0; i < count; ++i) {
        if (levels_[i] > 0) detail::write_array(out, upper_[i].data(), upper_[i].size());
    }
    storage_.save(out, count);
    if (!out) throw std::runtime_error("write failed for " + path.string());
}

template <class Storage>
BasicHnsw<Storage> BasicHnsw<Storage>::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());

    char magic[sizeof(kMagic)] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        throw std::runtime_error("not a vecsearch hnsw file: " + path.string());
    }
    if (detail::read_pod<std::uint32_t>(in) != kFormatVersion) {
        throw std::runtime_error("unsupported index format version");
    }
    if (detail::read_pod<std::uint8_t>(in) != Storage::kKind) {
        throw std::runtime_error("index was saved with a different storage type");
    }
    const auto metric = static_cast<Metric>(detail::read_pod<std::uint8_t>(in));
    const auto dim = static_cast<std::size_t>(detail::read_pod<std::uint64_t>(in));
    const auto capacity = static_cast<std::size_t>(detail::read_pod<std::uint64_t>(in));
    const auto count = static_cast<std::size_t>(detail::read_pod<std::uint64_t>(in));
    HnswParams params;
    params.m = static_cast<std::size_t>(detail::read_pod<std::uint64_t>(in));
    params.ef_construction = static_cast<std::size_t>(detail::read_pod<std::uint64_t>(in));
    params.seed = detail::read_pod<std::uint64_t>(in);
    const int max_level = detail::read_pod<std::int32_t>(in);
    const std::uint32_t entry = detail::read_pod<std::uint32_t>(in);
    if (count > capacity) throw std::runtime_error("corrupt index header");

    BasicHnsw index(dim, metric, capacity, params);
    detail::read_array(in, index.levels_.data(), count);
    detail::read_array(in, index.level0_.data(), count * (index.m0_ + 1));
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t level = index.levels_[i];
        if (level > 0) {
            index.upper_[i].resize(level * (params.m + 1));
            detail::read_array(in, index.upper_[i].data(), index.upper_[i].size());
        }
    }
    index.storage_.load(in, count);
    index.max_level_ = max_level;
    index.entry_point_ = entry;
    index.sync_->count.store(count, std::memory_order_release);
    return index;
}

template class BasicHnsw<FloatStorage>;
template class BasicHnsw<Sq8Storage>;

}
