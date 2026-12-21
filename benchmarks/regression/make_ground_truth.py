#!/usr/bin/env python3
import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
D = 1024
N_BASE = 90_000
N_INSERT = 9_000
N_QUERIES = 1_000
K = 100
SELECTIVITIES = [0.001, 0.01, 0.1, 0.5, 0.9, 0.99]
SEED = 42
QUERY_CHUNK = 100
MAGIC = b"PDXG"
VERSION = 1
MISSING = np.iinfo(np.uint32).max


def exact_knn(points, queries, k):
    points = points.astype(np.float64)
    queries = queries.astype(np.float64)
    points_norms = np.einsum("ij,ij->i", points, points)
    neighbors = np.full((len(queries), k), MISSING, dtype=np.uint32)
    n_found = min(k, len(points))
    for begin in range(0, len(queries), QUERY_CHUNK):
        chunk = queries[begin : begin + QUERY_CHUNK]
        distances = (
            np.einsum("ij,ij->i", chunk, chunk)[:, None] + points_norms - 2 * chunk @ points.T
        )
        nearest = np.argpartition(distances, n_found - 1, axis=1)[:, :n_found]
        for row, candidates in enumerate(nearest):
            order = np.lexsort((candidates, distances[row, candidates]))
            neighbors[begin + row, :n_found] = candidates[order]
    return neighbors


def main():
    parser = argparse.ArgumentParser(
        description="Exact ground truth of the PDX regression benchmarks on a 100k-row dataset"
    )
    parser.add_argument(
        "--data", type=Path, default=REPO_ROOT / "build-regression" / "data" / "mxbai_100k.bin"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "build-regression" / "data" / "ground-truth-90k-9k-1k.bin",
    )
    parser.add_argument("--dimensions", type=int, default=D)
    args = parser.parse_args()

    data = np.fromfile(args.data, dtype=np.float32).reshape(-1, args.dimensions)
    assert len(data) == N_BASE + N_INSERT + N_QUERIES, f"expected 100,000 rows, got {len(data)}"
    queries = data[-N_QUERIES:]
    rng = np.random.default_rng(SEED)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as output:
        output.write(MAGIC)
        output.write(
            struct.pack("<6I", VERSION, N_BASE, N_INSERT, N_QUERIES, K, len(SELECTIVITIES))
        )
        exact_knn(data[:N_BASE], queries, K).tofile(output)
        exact_knn(data[: N_BASE + N_INSERT], queries, K).tofile(output)
        for selectivity in SELECTIVITIES:
            n_passing = round(selectivity * N_BASE)
            passing = np.sort(rng.choice(N_BASE, n_passing, replace=False)).astype(np.uint32)
            neighbors = exact_knn(data[passing], queries, K)
            found = neighbors != MISSING
            neighbors[found] = passing[neighbors[found]]
            output.write(struct.pack("<fI", selectivity, n_passing))
            passing.tofile(output)
            neighbors.tofile(output)
            print(f"selectivity {selectivity:g}: {n_passing} passing rows")

    print(f"{hashlib.sha256(args.output.read_bytes()).hexdigest()}  {args.output.name}")


if __name__ == "__main__":
    main()
