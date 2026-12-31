"""
Demo D : who rescores? every segment (the old way) vs the shard (new in 1.21)

2-bit TurboQuant copy in RAM, 8 segments, originals either on disk (cold) or in RAM
(cached). for each setup: how many original vectors one search reads, recall@10
against exact search, and server-side latency (page cache warm).

the strategy is switched live on the SAME collection: nothing is rebuilt.
by_segment is what collections created before 1.21 keep, auto is the new default.

needs QDRANT__SERVICE__HARDWARE_REPORTING=true (already set in docker-compose.yml)

    python scripts/04_rescoring_strategy.py
"""

import numpy as np
from qdrant_client import models

from common import (
    AFTER_URL,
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

COL = "rescoring_news"
# the whole corpus is needed: smaller segments would stay unindexed
SEGMENTS, N_QUERIES, ROUNDS, K = 8, 500, 3, 10
VECTOR_BYTES = DIM * 4  # float32
RUNS = [  # (strategy, oversampling), None = not set, the default
    ("by_segment", None),
    ("auto", None),
    ("auto", 2.0),
    ("auto", 4.0),
    ("auto", 8.0),
]

client = connect("after", AFTER_URL)
vectors = embed([d["text"] for d in load_news()])
order = np.random.default_rng(77).permutation(len(vectors))
queries, base = vectors[order[:N_QUERIES]], vectors[order[N_QUERIES:]]
truth = brute_force_topk(base, queries, K)


def build(memory: models.Memory) -> int:
    recreate(
        client,
        COL,
        vectors_config=models.VectorParams(
            size=DIM,
            distance=models.Distance.COSINE,
            memory=memory,  # where the ORIGINAL vectors live
        ),
        quantization_config=models.TurboQuantization(
            turbo=models.TurboQuantQuantizationConfig(
                bits=models.TurboQuantBitSize.BITS2,  # rescored by default
                memory=models.Memory.PINNED,
            )
        ),
        optimizers_config=models.OptimizersConfigDiff(default_segment_number=SEGMENTS),
    )
    client.upload_collection(
        COL, vectors=base, ids=range(len(base)), batch_size=1000, wait=True
    )
    return wait_green(client, COL, min_indexed=int(len(base) * 0.95)).segments_count


def measure(strategy: str, oversampling: float | None) -> dict:
    # <-- new in 1.21, applies to the next search
    client.update_collection(COL, rescoring_strategy=strategy)
    params = models.SearchParams(
        quantization=models.QuantizationSearchParams(oversampling=oversampling)
    )
    lat, recall, read = np.zeros((ROUNDS, N_QUERIES)), [], []
    for r in range(ROUNDS + 1):  # round 0 is warmup
        for qi, q in enumerate(queries):
            res = client.http.search_api.query_points(
                COL,
                query_request=models.QueryRequest(
                    query=q.tolist(), limit=K, params=params
                ),
            )
            if r == 0:
                continue
            lat[r - 1, qi] = res.time * 1000
            if r == 1:
                if res.usage is None or res.usage.hardware is None:
                    raise SystemExit("start the server with HARDWARE_REPORTING=true")
                ids = {p.id for p in res.result.points}
                recall.append(len(ids & set(truth[qi].tolist())) / K)
                read.append(res.usage.hardware.vector_io_read / VECTOR_BYTES)
    per_query = np.median(lat, axis=0)
    return {
        "strategy": strategy,
        "oversampling": oversampling,
        "originals_read_per_query": float(np.mean(read)),
        "recall_at_10": float(np.mean(recall)),
        "p50_ms": pct(per_query, 50),
        "p95_ms": pct(per_query, 95),
    }


rows, segments = [], {}
for memory in (models.Memory.COLD, models.Memory.CACHED):
    segments[memory.value] = build(memory)
    print(f"originals {memory.value}: {segments[memory.value]} segments")
    rows += [{"originals": memory.value, **measure(*run)} for run in RUNS]
    client.delete_collection(COL)  # ours, built above; next round builds it again

print("\n(the server only counts reads of originals that live on disk)")
print_table(
    [
        "originals",
        "strategy",
        "oversampling",
        "originals read",
        "recall@10",
        "p50 ms",
        "p95 ms",
    ],
    [
        [
            r["originals"],
            r["strategy"],
            r["oversampling"] or "-",
            f"{r['originals_read_per_query']:.0f}" if r["originals"] == "cold" else "-",
            f"{r['recall_at_10']:.4f}",
            f"{r['p50_ms']:.2f}",
            f"{r['p95_ms']:.2f}",
        ]
        for r in rows
    ],
)
save_results(
    "04_rescoring_strategy",
    {"after": client},
    {
        "n_points": len(base),
        "dim": DIM,
        "segments": segments,
        "n_queries": N_QUERIES,
        "rows": rows,
    },
)
