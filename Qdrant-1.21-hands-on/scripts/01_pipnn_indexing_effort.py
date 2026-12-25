"""
Demo A : HNSW build on ONE large segment, classic vs PiPNN, at every indexing_effort

    1.20.2                         -> classic build, ef_construct=100
    1.21.0 indexing_algorithm=hnsw -> classic build, effort sets ef_construct
    1.21.0 indexing_algorithm=auto -> PiPNN (the new default), effort sets its internals

for each run: switch indexing on, time the build, then measure recall@10 against
exact (numpy brute force) search. builds are repeated and the median is reported.

    python scripts/01_pipnn_indexing_effort.py
"""

import argparse
import time

import numpy as np
from qdrant_client import models

from common import (
    AFTER_URL,
    BEFORE_URL,
    DIM,
    brute_force_topk,
    connect,
    embed,
    load_news,
    pct,
    print_table,
    recreate,
    save_results,
    wait_green,
)

COL = "hnsw_build"
K, M, N_QUERIES = 10, 16, 500
HNSW_EF = [32, 64, 128]  # search-time beam, same for every run
PIPNN_MIN_POINTS = 30_000  # below this, "auto" still builds the classic way

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None, help="use only the first N rows")
parser.add_argument("--repeats", type=int, default=3)
args = parser.parse_args()

servers = {
    "before": connect("before", BEFORE_URL),
    "after": connect("after ", AFTER_URL),
}
vectors = embed([d["text"] for d in load_news(args.limit)])
# held-out queries: real articles that are never uploaded
order = np.random.default_rng(77).permutation(len(vectors))
queries, base = vectors[order[:N_QUERIES]], vectors[order[N_QUERIES:]]
if len(base) < PIPNN_MIN_POINTS:
    raise SystemExit(f"need >= {PIPNN_MIN_POINTS:,} points in one segment for PiPNN")
truth = brute_force_topk(base, queries, K)


def config(algorithm: str | None, effort: str | None) -> models.HnswConfigDiff:
    if algorithm is None:  # 1.20.2 does not know the new parameters
        return models.HnswConfigDiff(m=M, ef_construct=100)
    return models.HnswConfigDiff(
        m=M, indexing_algorithm=algorithm, indexing_effort=effort
    )


def run(server: str, algorithm: str | None, effort: str | None) -> dict:
    client = servers[server]
    recreate(
        client,
        COL,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
        hnsw_config=config(algorithm, effort),
        optimizers_config=models.OptimizersConfigDiff(
            default_segment_number=1,  # everything in ONE segment, so it is "large"
            max_segment_size=10_000_000,  # KB, never split it
            indexing_threshold=0,  # 0 = no HNSW while we upload
        ),
    )
    client.upload_collection(
        COL, vectors=base, ids=range(len(base)), batch_size=1000, wait=True
    )
    wait_green(client, COL)

    t0 = time.perf_counter()
    client.update_collection(
        COL, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000)
    )
    wait_green(client, COL, min_indexed=int(len(base) * 0.99))
    build_s = time.perf_counter() - t0

    search = {}
    for ef in HNSW_EF:
        params = models.SearchParams(hnsw_ef=ef)
        hits, lat = [], []
        for qi, q in enumerate(queries):
            t = time.perf_counter()
            res = client.query_points(
                COL, query=q.tolist(), limit=K, search_params=params
            )
            lat.append((time.perf_counter() - t) * 1000)
            hits.append(len({p.id for p in res.points} & set(truth[qi].tolist())) / K)
        search[ef] = {"recall": float(np.mean(hits)), "p50_ms": pct(lat, 50)}
    client.delete_collection(COL)
    return {"build_s": build_s, "search": search}


RUNS = [
    ("before", None, None),
    ("after", "hnsw", "medium"),
    ("after", "hnsw", "xhigh"),
    ("after", "auto", "low"),
    ("after", "auto", "medium"),
    ("after", "auto", "high"),
    ("after", "auto", "xhigh"),
]
samples: dict[tuple, list[dict]] = {r: [] for r in RUNS}
for repeat in range(args.repeats):  # interleaved, so noise hits every config equally
    for r in RUNS:
        samples[r].append(run(*r))
        print(f"repeat {repeat + 1}: {r} built in {samples[r][-1]['build_s']:.1f} s")

rows = []
for (server, algorithm, effort), runs in samples.items():
    rows.append(
        {
            "server": server,
            "builder": "pipnn" if algorithm == "auto" else "classic",
            "indexing_algorithm": algorithm,
            "indexing_effort": effort,
            "build_s": pct([r["build_s"] for r in runs], 50),
            "build_s_all": [r["build_s"] for r in runs],
            "search": [
                {
                    "hnsw_ef": ef,
                    "recall_at_10": float(
                        np.mean([r["search"][ef]["recall"] for r in runs])
                    ),
                    "p50_ms": pct([r["search"][ef]["p50_ms"] for r in runs], 50),
                }
                for ef in HNSW_EF
            ],
        }
    )

print()
print_table(
    ["server", "builder", "effort", "build s"]
    + [f"recall@10 ef={e}" for e in HNSW_EF]
    + [f"p50 ms ef={e}" for e in HNSW_EF],
    [
        [r["server"], r["builder"], r["indexing_effort"] or "-", f"{r['build_s']:.1f}"]
        + [f"{s['recall_at_10']:.4f}" for s in r["search"]]
        + [f"{s['p50_ms']:.2f}" for s in r["search"]]
        for r in rows
    ],
)
save_results(
    "01_pipnn_indexing_effort",
    servers,
    {
        "n_points": len(base),
        "dim": DIM,
        "m": M,
        "k": K,
        "n_queries": N_QUERIES,
        "repeats": args.repeats,
        "rows": rows,
    },
)
