#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "args.hpp"
#include "vecsearch/vecsearch.hpp"

namespace {

using namespace vecsearch;
using Clock = std::chrono::steady_clock;

constexpr const char* kUsage = R"(vecsearch_bench: build an index and measure recall against exact search

options:
  --base FILE          base vectors in .fvecs format (required)
  --query FILE         query vectors in .fvecs format (required)
  --gt FILE            ground truth neighbors in .ivecs format, computed exactly when absent
  --save-gt FILE       write the computed ground truth to FILE
  --index KIND         hnsw, hnsw-sq8 or flat (default hnsw)
  --metric NAME        l2, ip or cosine (default l2)
  --k K                neighbors per query (default 10)
  --m M                graph degree (default 16)
  --efc E              construction beam width (default 200)
  --ef LIST            comma separated search beam widths (default 10,20,40,80,120,200,400)
  --max-base N         use only the first N base vectors
  --max-queries Q      use only the first Q queries
  --build-threads T    threads used to build, 0 for all cores (default 0)
  --search-threads T   threads for the batched throughput column, 0 for all cores (default 0)
  --save-index FILE    save the built index
  --csv FILE           append one row per ef to FILE
  --label NAME         dataset label for the csv (default derived from --base)
)";

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string human_bytes(std::size_t bytes) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << static_cast<double>(bytes) / (1024.0 * 1024.0) << " MiB";
    return out.str();
}

struct Row {
    std::string ef;
    double recall = 0.0;
    double qps_single = 0.0;
    double mean_us = 0.0;
    double p50_us = 0.0;
    double p99_us = 0.0;
    double qps_parallel = 0.0;
};

template <class SearchOne, class SearchMany>
Row measure(const Matrix& queries, std::size_t k, const IdMatrix& truth, std::size_t threads,
            SearchOne&& one, SearchMany&& many) {
    Row row;
    std::vector<Neighbor> results(queries.rows * k);
    std::vector<double> latencies(queries.rows);

    const auto total_start = Clock::now();
    for (std::size_t q = 0; q < queries.rows; ++q) {
        const auto start = Clock::now();
        const std::vector<Neighbor> found = one(queries.row(q));
        latencies[q] = seconds_since(start) * 1e6;
        std::copy(found.begin(), found.end(), results.begin() + static_cast<std::ptrdiff_t>(q * k));
    }
    const double total = seconds_since(total_start);

    row.recall = recall_at_k(results.data(), queries.rows, k, truth);
    row.qps_single = static_cast<double>(queries.rows) / total;
    row.mean_us = std::accumulate(latencies.begin(), latencies.end(), 0.0) / static_cast<double>(queries.rows);
    std::sort(latencies.begin(), latencies.end());
    row.p50_us = latencies[latencies.size() / 2];
    row.p99_us = latencies[std::min(latencies.size() - 1, latencies.size() * 99 / 100)];

    const auto parallel_start = Clock::now();
    many(results.data(), threads);
    row.qps_parallel = static_cast<double>(queries.rows) / seconds_since(parallel_start);
    return row;
}

void print_rows(const std::vector<Row>& rows, std::size_t k, std::size_t threads) {
    std::cout << "\n| ef | recall@" << k << " | QPS (1 thread) | mean latency (us) | p50 (us) | p99 (us) | QPS ("
              << threads << " threads) |\n";
    std::cout << "|---:|---:|---:|---:|---:|---:|---:|\n";
    std::cout << std::fixed;
    for (const Row& r : rows) {
        std::cout << "| " << r.ef << " | " << std::setprecision(4) << r.recall << " | " << std::setprecision(0)
                  << r.qps_single << " | " << std::setprecision(1) << r.mean_us << " | " << r.p50_us << " | "
                  << r.p99_us << " | " << std::setprecision(0) << r.qps_parallel << " |\n";
    }
}

struct RunInfo {
    std::string label;
    std::string kind;
    Metric metric;
    std::size_t n;
    std::size_t dim;
    std::size_t m;
    std::size_t efc;
    std::size_t k;
    double build_seconds;
    std::size_t memory;
};

void append_csv(const std::filesystem::path& path, const RunInfo& info, const std::vector<Row>& rows) {
    const bool fresh = !std::filesystem::exists(path);
    std::ofstream out(path, std::ios::app);
    if (!out) throw std::runtime_error("cannot open " + path.string());
    if (fresh) {
        out << "label,index,metric,backend,n,dim,m,ef_construction,ef,k,recall,qps_1t,mean_us,p50_us,p99_us,"
               "qps_mt,build_s,memory_bytes\n";
    }
    for (const Row& r : rows) {
        out << info.label << ',' << info.kind << ',' << metric_name(info.metric) << ',' << simd_backend() << ','
            << info.n << ',' << info.dim << ',' << info.m << ',' << info.efc << ',' << r.ef << ',' << info.k << ','
            << r.recall << ',' << r.qps_single << ',' << r.mean_us << ',' << r.p50_us << ',' << r.p99_us << ','
            << r.qps_parallel << ',' << info.build_seconds << ',' << info.memory << '\n';
    }
}

template <class Index>
std::vector<Row> sweep(const Index& index, const Matrix& queries, std::size_t k, const IdMatrix& truth,
                       const std::vector<std::size_t>& efs, std::size_t threads) {
    std::vector<Row> rows;
    for (std::size_t ef : efs) {
        Row row = measure(
            queries, k, truth, threads, [&](const float* q) { return index.search(q, k, ef); },
            [&](Neighbor* out, std::size_t t) { index.search_batch(queries.data(), queries.rows, k, ef, out, t); });
        row.ef = std::to_string(ef);
        rows.push_back(row);
    }
    return rows;
}

template <class Index>
std::vector<Row> run_hnsw(Index& index, const Matrix& base, const Matrix& queries, const IdMatrix& truth,
                          const cli::Args& args, RunInfo& info, std::size_t build_threads,
                          std::size_t search_threads) {
    const auto start = Clock::now();
    index.train(base.data(), base.rows);
    index.add_batch(base.data(), base.rows, build_threads);
    info.build_seconds = seconds_since(start);
    const HnswStats stats = index.stats();
    info.memory = stats.memory_bytes;

    std::cout << "build: " << std::fixed << std::setprecision(2) << info.build_seconds << " s with "
              << resolve_threads(build_threads) << " threads (" << std::setprecision(0)
              << static_cast<double>(base.rows) / info.build_seconds << " vectors/s), max level "
              << stats.max_level << ", mean level-0 degree " << std::setprecision(1) << stats.mean_level0_degree
              << ", index memory " << human_bytes(stats.memory_bytes) << " (vectors "
              << human_bytes(index.storage().bytes_per_vector() * base.rows) << ")\n";

    if (args.has("save-index")) {
        index.save(args.text("save-index"));
        std::cout << "saved index to " << args.text("save-index") << '\n';
    }
    return sweep(index, queries, info.k, truth, args.sizes("ef", "10,20,40,80,120,200,400"), search_threads);
}

int run(const cli::Args& args) {
    const std::filesystem::path base_path = args.required("base");
    const Metric metric = parse_metric(args.text("metric", "l2"));
    const std::string kind = args.text("index", "hnsw");
    const std::size_t k = args.size("k", 10);
    const std::size_t build_threads = args.size("build-threads", 0);
    const std::size_t search_threads = resolve_threads(args.size("search-threads", 0));

    const Matrix base = read_fvecs(base_path, args.size("max-base", 0));
    const Matrix queries = read_fvecs(args.required("query"), args.size("max-queries", 0));
    if (base.cols != queries.cols) throw std::runtime_error("base and query dimensions differ");

    std::cout << "simd backend: " << simd_backend() << '\n';
    std::cout << "base: " << base.rows << " x " << base.cols << ", queries: " << queries.rows
              << ", metric: " << metric_name(metric) << ", k: " << k << '\n';

    FlatIndex exact(base.cols, metric);
    exact.add(base.data(), base.rows);

    IdMatrix truth;
    if (args.has("gt")) {
        truth = read_ivecs(args.text("gt"), queries.rows);
        std::cout << "ground truth: loaded " << truth.rows << " x " << truth.cols << '\n';
    } else {
        std::vector<Neighbor> exact_results(queries.rows * k);
        const auto start = Clock::now();
        exact.search_batch(queries.data(), queries.rows, k, exact_results.data(), 0);
        const double elapsed = seconds_since(start);
        truth = to_ids(exact_results.data(), queries.rows, k);
        std::cout << "ground truth: exact search in " << std::fixed << std::setprecision(2) << elapsed
                  << " s using " << resolve_threads(0) << " threads\n";
        if (args.has("save-gt")) write_ivecs(args.text("save-gt"), truth);
    }

    RunInfo info{args.text("label", base_path.stem().string()), kind, metric, base.rows, base.cols,
                 args.size("m", 16), args.size("efc", 200), k, 0.0, 0};
    const HnswParams params{info.m, info.efc, 100};

    std::vector<Row> rows;
    if (kind == "flat") {
        info.m = 0;
        info.efc = 0;
        info.memory = base.rows * base.cols * sizeof(float);
        Row row = measure(
            queries, k, truth, search_threads, [&](const float* q) { return exact.search(q, k); },
            [&](Neighbor* out, std::size_t t) { exact.search_batch(queries.data(), queries.rows, k, out, t); });
        row.ef = "exact";
        rows.push_back(row);
    } else if (kind == "hnsw") {
        auto index = std::make_unique<HnswIndex>(base.cols, metric, base.rows, params);
        rows = run_hnsw(*index, base, queries, truth, args, info, build_threads, search_threads);
    } else if (kind == "hnsw-sq8") {
        auto index = std::make_unique<HnswSq8Index>(base.cols, metric, base.rows, params);
        rows = run_hnsw(*index, base, queries, truth, args, info, build_threads, search_threads);
    } else {
        throw std::invalid_argument("unknown index kind " + kind);
    }

    std::cout << "\nindex: " << kind;
    if (kind != "flat") std::cout << " (M=" << info.m << ", efConstruction=" << info.efc << ")";
    print_rows(rows, k, search_threads);
    if (args.has("csv")) append_csv(args.text("csv"), info, rows);
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        const cli::Args args(argc, argv);
        if (args.has("help") || !args.has("base") || !args.has("query")) {
            std::cout << kUsage;
            return args.has("help") ? 0 : 1;
        }
        args.allow({"base", "query", "gt", "save-gt", "index", "metric", "k", "m", "efc", "ef", "max-base",
                    "max-queries", "build-threads", "search-threads", "save-index", "csv", "label", "help"});
        return run(args);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
