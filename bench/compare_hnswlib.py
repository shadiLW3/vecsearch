import argparse
import csv
import os
import sys
import time

import numpy as np


def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"empty file {path}")
    dim = int(raw[0])
    rows = raw.reshape(-1, dim + 1)
    return rows[:, 1:].copy().view(dtype)


def main():
    parser = argparse.ArgumentParser(description="Measure hnswlib on the same data and settings as vecsearch_bench")
    parser.add_argument("--base", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--metric", default="l2", choices=["l2", "ip", "cosine"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--efc", type=int, default=200)
    parser.add_argument("--ef", default="10,20,40,80,120,200,400")
    parser.add_argument("--build-threads", type=int, default=os.cpu_count())
    parser.add_argument("--csv")
    parser.add_argument("--label", default="dataset")
    args = parser.parse_args()

    import hnswlib

    base = read_vecs(args.base, np.float32)
    queries = read_vecs(args.query, np.float32)
    truth = read_vecs(args.gt, np.int32)[: len(queries), : args.k]

    index = hnswlib.Index(space=args.metric, dim=base.shape[1])
    index.init_index(max_elements=len(base), M=args.m, ef_construction=args.efc, random_seed=100)
    index.set_num_threads(args.build_threads)
    start = time.perf_counter()
    index.add_items(base, np.arange(len(base)))
    build_seconds = time.perf_counter() - start
    print(f"hnswlib build: {build_seconds:.2f} s with {args.build_threads} threads")

    index.set_num_threads(1)
    rows = []
    print(f"\n| ef | recall@{args.k} | QPS (1 thread) |")
    print("|---:|---:|---:|")
    for ef in [int(x) for x in args.ef.split(",") if x]:
        index.set_ef(ef)
        start = time.perf_counter()
        labels, _ = index.knn_query(queries, k=args.k)
        elapsed = time.perf_counter() - start
        hits = sum(len(set(labels[i]) & set(truth[i])) for i in range(len(queries)))
        recall = hits / (len(queries) * args.k)
        qps = len(queries) / elapsed
        rows.append((ef, recall, qps))
        print(f"| {ef} | {recall:.4f} | {qps:.0f} |")

    if args.csv:
        fresh = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as handle:
            writer = csv.writer(handle)
            if fresh:
                writer.writerow(["label", "library", "metric", "n", "dim", "m", "ef_construction", "ef", "k",
                                 "recall", "qps_1t", "build_s"])
            for ef, recall, qps in rows:
                writer.writerow([args.label, "hnswlib", args.metric, len(base), base.shape[1], args.m, args.efc,
                                 ef, args.k, recall, qps, build_seconds])
    return 0


if __name__ == "__main__":
    sys.exit(main())
