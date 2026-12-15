import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"hnsw": "#2a6fdb", "hnsw-sq8": "#e07b39", "hnswlib": "#7a7a7a"}
NAMES = {"hnsw": "vecsearch HNSW", "hnsw-sq8": "vecsearch HNSW + SQ8", "hnswlib": "hnswlib"}


def load(path, key):
    with open(path) as handle:
        for row in csv.DictReader(handle):
            yield row, row[key]


def main():
    parser = argparse.ArgumentParser(description="Plot recall against single-thread QPS")
    parser.add_argument("--results", required=True)
    parser.add_argument("--hnswlib")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    series = defaultdict(list)
    exact_qps = None
    for row, kind in load(args.results, "index"):
        if row["label"] != args.label:
            continue
        if kind == "flat":
            exact_qps = float(row["qps_1t"])
        else:
            series[kind].append((float(row["recall"]), float(row["qps_1t"])))
    if args.hnswlib:
        for row, _ in load(args.hnswlib, "library"):
            if row["label"] == args.label:
                series["hnswlib"].append((float(row["recall"]), float(row["qps_1t"])))

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for kind in ["hnsw", "hnsw-sq8", "hnswlib"]:
        points = sorted(series.get(kind, []))
        if not points:
            continue
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", markersize=4, linewidth=1.8,
                color=COLORS[kind], label=NAMES[kind], linestyle="--" if kind == "hnswlib" else "-")
    if exact_qps:
        ax.axhline(exact_qps, color="#b03a2e", linewidth=1.2, linestyle=":", label="exact search")
    ax.set_yscale("log")
    ax.set_xlabel("recall@10")
    ax.set_ylabel("queries per second, 1 thread (log)")
    ax.set_title(args.label, fontsize=11)
    ax.grid(True, which="major", color="#dddddd", linewidth=0.6)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
