"""
Demo B : HNSW build on ONE large segment, PiPNN (1.20.1) vs classic (1.20.2, #11553)

for each run: upload with indexing off, switch indexing on, time the build,
then measure recall@10 against exact (numpy brute force) search.

    before (1.20.1) builds large segments with PiPNN  -> ef_construct is ignored
    after  (1.20.2) builds them the classic way        -> ef_construct matters

    python scripts/02_hnsw_build_pipnn_vs_classic.py
"""

import argparse
import json
import time
from typing import Any
import urllib.request

import numpy as np
from qdrant_client import models

from common import (
    AFTER_URL,
    BEFORE_URL,
    brute_force_topk,
    get_clients,
    load_dataset,
    pct,
    print_table,
    recreate,
    save_results,
    server_versions,
    upload,
    wait_green,
)

COL = "hnsw_build"
K, M = 10, 16
EF_CONSTRUCT = [100, 400]  # 100 is the Qdrant default
HNSW_EF = [64, 128]  # search-time beam, same for every run
PIPNN_MIN_POINTS = 30_000  # below this, 1.20.1 does not use PiPNN at all
URLS = {"before": BEFORE_URL, "after": AFTER_URL}

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None, help="use only the first N rows")
parser.add_argument(
    "--synthetic", type=int, default=0, help="smoke test with N random vectors"
)
args = parser.parse_args()

clients = get_clients()
versions = server_versions(clients)
if not versions["before"].startswith("1.20.1"):
    print(
        "WARNING: 'before' should be 1.20.1. 1.20.0 has no PiPNN, and its builds are "
        "slowed by the many-core regression fixed in #11343."
    )
base, queries, _ = load_dataset(args.limit, args.synthetic)
if len(base) < PIPNN_MIN_POINTS:
    raise SystemExit(
        f"need >= {PIPNN_MIN_POINTS:,} points in one segment for PiPNN to apply"
    )
truth = brute_force_topk(base, queries, K)


def largest_segment(url: str) -> int | None:
    """best effort: points in the biggest segment of COL, read from /telemetry."""
    try:
        with urllib.request.urlopen(
            f"{url}/telemetry?details_level=6", timeout=30
        ) as r:
            cols = json.load(r)["result"]["collections"]["collections"]
        col = next(c for c in cols if c["id"] == COL)
        return max(
            s["info"]["num_points"]
            for sh in col["shards"]
            for s in sh["local"]["segments"]
        )
    except Exception:
        return None


def run(server: str, ef_construct: int) -> dict:
    client = clients[server]
    recreate(
        client,
        COL,
        vectors_config=models.VectorParams(
            size=base.shape[1], distance=models.Distance.COSINE
        ),
        hnsw_config=models.HnswConfigDiff(m=M, ef_construct=ef_construct),
        optimizers_config=models.OptimizersConfigDiff(
            default_segment_number=1,  # everything in ONE segment, so it is "large"
            max_segment_size=10_000_000,  # KB, never split it
            indexing_threshold=0,  # 0 = no HNSW while we upload
        ),
    )
    upload(client, COL, base)
    wait_green(client, COL)

    t0 = time.perf_counter()
    client.update_collection(
        COL, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000)
    )
    wait_green(client, COL, min_indexed=int(len(base) * 0.99))
    build_s = time.perf_counter() - t0

    out: dict[str, Any] = {
        "server": server,
        "version": versions[server],
        "ef_construct": ef_construct,
        "build_s": build_s,
        "largest_segment_points": largest_segment(URLS[server]),
        "search": [],
    }
    for ef in HNSW_EF:
        params = models.SearchParams(hnsw_ef=ef)
        for q in queries[:20]:  # warmup
            client.query_points(COL, query=q.tolist(), limit=K, search_params=params)
        recalls, lat = [], []
        for qi, q in enumerate(queries):
            t = time.perf_counter()
            res = client.query_points(
                COL, query=q.tolist(), limit=K, search_params=params
            )
            lat.append((time.perf_counter() - t) * 1000)
            recalls.append(
                len({p.id for p in res.points} & set(truth[qi].tolist())) / K
            )
        out["search"].append(
            {
                "hnsw_ef": ef,
                "recall_at_10": float(np.mean(recalls)),
                "p50_ms": pct(lat, 50),
            }
        )
    client.delete_collection(COL)
    return out


runs = []
for server in ["before", "after"]:
    for ef_construct in EF_CONSTRUCT:
        print(
            f"building on {server} ({versions[server]}) with ef_construct={ef_construct} ..."
        )
        runs.append(run(server, ef_construct))

print()
print_table(
    ["server", "version", "ef_construct", "build s", "largest segment"]
    + [f"recall@10 ef={e}" for e in HNSW_EF]
    + [f"p50 ms ef={e}" for e in HNSW_EF],
    [
        [r["server"], r["version"], r["ef_construct"], f"{r['build_s']:.1f}"]
        + [f"{r['largest_segment_points']:,}" if r["largest_segment_points"] else "?"]
        + [f"{s['recall_at_10']:.4f}" for s in r["search"]]
        + [f"{s['p50_ms']:.2f}" for s in r["search"]]
        for r in runs
    ],
)
print(
    "\nwhich builder ran? check the server logs:\n"
    '  docker compose logs | grep "Finish main graph"   ->  "... with PiPNN" or "... with HNSW"'
)
save_results(
    "02_hnsw_build",
    versions,
    {
        "n_points": len(base),
        "m": M,
        "k": K,
        "synthetic": bool(args.synthetic),
        "runs": runs,
    },
)
