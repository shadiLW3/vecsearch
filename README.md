# vecsearch

[![ci](https://github.com/shadiLW3/vecsearch/actions/workflows/ci.yml/badge.svg)](https://github.com/shadiLW3/vecsearch/actions/workflows/ci.yml)

Approximate nearest neighbor search for dense embeddings, written from scratch in C++20.

vecsearch implements the HNSW graph index (Malkov and Yashunin, 2016) with SIMD distance kernels,
multithreaded construction, 8-bit scalar quantization and a compact on-disk format. It is the
retrieval layer that sits behind semantic search, RAG pipelines and recommendation systems: given a
query embedding, return the k most similar vectors out of millions in well under a millisecond.

On a 1M x 128 benchmark it finds **98.8% of the true 10 nearest neighbors at 5,356 queries per
second on a single core, 206x faster than exact search**, with throughput on par with
[hnswlib](https://github.com/nmslib/hnswlib) on the same machine.

![recall vs throughput on 1M vectors](docs/recall_qps_1m_128.png)

## Features

- **HNSW index** with the neighbor-selection heuristic from the paper, a multi-layer graph with
  `2M` links on the base layer and `M` above it, and greedy descent from a single entry point.
- **Parallel construction.** Inserts run concurrently with one mutex per node, so building scales
  across cores. The suite runs under ThreadSanitizer in CI.
- **SIMD kernels** for L2 and inner product: AVX2 + FMA on x86-64 chosen at runtime with
  `__builtin_cpu_supports`, NEON on ARM64 (Apple Silicon), and a portable fallback. Set
  `VECSEARCH_FORCE_SCALAR=1` to force the fallback.
- **8-bit scalar quantization** (`HnswSq8Index`): per-dimension min/max codes and asymmetric
  distance kernels that decode bytes to floats inside SIMD registers. Vector storage shrinks 4x.
- **Three metrics:** L2, inner product and cosine (vectors are normalized on insert).
- **Exact `FlatIndex`** for ground truth and small collections, batched across threads.
- **Persistence:** versioned binary save and load. A loaded index accepts more inserts.
- **Tooling:** a dataset generator, a recall and latency benchmark, a kernel micro-benchmark and a
  script that runs hnswlib on the same data for comparison.

## Quick start

```cpp
#include "vecsearch/vecsearch.hpp"

vecsearch::HnswIndex index(dim, vecsearch::Metric::Cosine, capacity, {.m = 16, .ef_construction = 200});
index.add_batch(embeddings.data(), n);

for (const vecsearch::Neighbor& hit : index.search(query, 10, 64)) {
    std::cout << hit.id << ' ' << hit.distance << '\n';
}

index.save("embeddings.vsi");
auto restored = vecsearch::HnswIndex::load("embeddings.vsi");
```

With quantization, train the quantizer on a sample before adding:

```cpp
vecsearch::HnswSq8Index index(dim, vecsearch::Metric::L2, capacity);
index.train(sample.data(), sample_rows);
index.add_batch(embeddings.data(), n);
```

Ids are assigned in insertion order starting at 0. Searches are thread safe with each other. Inserts
are thread safe with each other but should not run at the same time as searches.

## Build

Requires CMake 3.20+ and a C++20 compiler (GCC 11+, Clang 14+, Apple Clang 15+).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

GoogleTest is used from the system when installed and fetched otherwise. Options:

| option | default | effect |
|---|---|---|
| `VECSEARCH_BUILD_TESTS` | `ON` | unit tests |
| `VECSEARCH_BUILD_TOOLS` | `ON` | `vecsearch_gen`, `vecsearch_bench`, `vecsearch_kernels` |
| `VECSEARCH_NATIVE` | `OFF` | `-march=native` / `-mcpu=native` |
| `VECSEARCH_SANITIZE` | `OFF` | AddressSanitizer and UndefinedBehaviorSanitizer |
| `VECSEARCH_TSAN` | `OFF` | ThreadSanitizer |
| `VECSEARCH_WERROR` | `OFF` | warnings as errors |

To use it from another CMake project, `add_subdirectory(vecsearch)` or install it and call
`find_package(vecsearch)`, then link `vecsearch::vecsearch`.

## Benchmarks

All numbers below were measured on a 4 vCPU Intel Xeon cloud VM at 2.3 GHz (AVX2 kernels), GCC 13,
Release build, k = 10, M = 16, efConstruction = 200, 1,000 queries. Recall@10 is measured against
exact search. Single-thread QPS times each query one after another. Raw results are in
[`bench/results`](bench/results).

The datasets are synthetic: vectors drawn from a Gaussian mixture in a low-dimensional latent space,
projected to the output dimension with a random linear map plus noise, which mimics the clustered,
low intrinsic dimension structure of real embeddings. Real datasets such as SIFT1M are usually
harder at the same settings. Commands for running SIFT1M are below.

### 1M vectors, 128 dimensions

| index | ef | recall@10 | QPS, 1 thread | p99 latency | QPS, 4 threads |
|---|---:|---:|---:|---:|---:|
| exact (flat) | | 1.0000 | 26 | 55.4 ms | 97 |
| HNSW | 20 | 0.8512 | 15,500 | 125 us | 60,394 |
| HNSW | 40 | 0.9489 | 9,171 | 199 us | 33,070 |
| HNSW | 80 | 0.9882 | 5,356 | 315 us | 18,608 |
| HNSW | 120 | 0.9972 | 3,880 | 435 us | 13,284 |
| HNSW + SQ8 | 40 | 0.9367 | 7,654 | 234 us | 26,475 |
| HNSW + SQ8 | 80 | 0.9702 | 4,407 | 406 us | 19,673 |

| index | build time (4 threads) | index memory | vector storage |
|---|---:|---:|---:|
| HNSW | 82.9 s | 642 MiB | 488 MiB |
| HNSW + SQ8 | 77.2 s | 276 MiB | 122 MiB |

Quantization cuts vector storage by 4x and the whole index by 2.3x. Its recall levels off at 0.978
because 8-bit codes cannot separate the closest candidates exactly.

### Comparison with hnswlib

hnswlib 0.8.0 was built from source by pip on the same machine and run with the same parameters
through [`bench/compare_hnswlib.py`](bench/compare_hnswlib.py), single threaded, on the same data
and ground truth.

| dataset | ef | vecsearch recall | vecsearch QPS | hnswlib recall | hnswlib QPS |
|---|---:|---:|---:|---:|---:|
| 1M x 128 | 40 | 0.9489 | 9,171 | 0.9561 | 8,695 |
| 1M x 128 | 80 | 0.9882 | 5,356 | 0.9898 | 5,008 |
| 500K x 256 | 40 | 0.9931 | 7,783 | 0.9923 | 9,143 |
| 500K x 256 | 80 | 0.9993 | 5,345 | 0.9997 | 6,350 |

Build times were 82.9 s against 88.2 s on 1M x 128 and 46.7 s against 50.1 s on 500K x 256. At 128
dimensions the two are within a few percent of each other. At 256 dimensions hnswlib is about 15%
faster per query. Exact search on the 500K x 256 set runs at 24 QPS on one thread.

![recall vs throughput on 500K vectors](docs/recall_qps_500k_256.png)

### Reproduce

```bash
./build/tools/vecsearch_gen --out synth128 --n 1000000 --queries 1000 --dim 128
./build/tools/vecsearch_bench --base synth128_base.fvecs --query synth128_query.fvecs \
    --index flat --save-gt synth128_gt.ivecs --csv results.csv
./build/tools/vecsearch_bench --base synth128_base.fvecs --query synth128_query.fvecs \
    --gt synth128_gt.ivecs --index hnsw --csv results.csv
./build/tools/vecsearch_bench --base synth128_base.fvecs --query synth128_query.fvecs \
    --gt synth128_gt.ivecs --index hnsw-sq8 --csv results.csv
python3 bench/compare_hnswlib.py --base synth128_base.fvecs --query synth128_query.fvecs \
    --gt synth128_gt.ivecs --csv hnswlib.csv
python3 bench/plot.py --results results.csv --hnswlib hnswlib.csv --label synth128_base --out plot.png
```

The 500K x 256 set used `--n 500000 --dim 256 --latent 64 --clusters 1024 --noise 0.3`.
For SIFT1M, download `sift_base.fvecs`, `sift_query.fvecs` and `sift_groundtruth.ivecs` from the
[INRIA TEXMEX corpus](http://corpus-texmex.irisa.fr/) and pass them as `--base`, `--query` and
`--gt`. `vecsearch_kernels` compares the SIMD kernels against the portable fallback on your machine.

## How it works

Each vector gets a random top layer drawn from an exponential distribution, so upper layers hold
exponentially fewer nodes and act as an express lane. A query starts at the top-level entry point,
moves greedily toward the query on each upper layer, then runs a beam search of width `ef` on the
base layer, keeping a min-heap of candidates and a max-heap of the best `ef` results seen so far.

When a vector is inserted, its candidate neighbors are filtered with the HNSW heuristic: a candidate
is kept only if it is closer to the new vector than to any neighbor already kept. This favors links
that point in different directions and keeps the graph navigable on clustered data. When a neighbor's
list overflows, the same heuristic prunes it back to `M` (or `2M` on the base layer).

Concurrency uses one mutex per node. Readers copy a node's link list under its lock, writers update
it under the same lock, and a global lock is held only when an insert raises the top level of the
graph. Visited sets are epoch-tagged arrays reused from a pool, so a search never clears memory.

## Layout

```
include/vecsearch/   public headers
src/                 library implementation and SIMD kernels
tests/               GoogleTest suite (distance, quantizer, flat, HNSW, IO, threading)
tools/               dataset generator, benchmark, kernel micro-benchmark
examples/            minimal usage example
bench/               hnswlib comparison, plotting, raw results
```

## License

MIT
