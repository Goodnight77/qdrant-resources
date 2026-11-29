"""
Demo A : batch search with ONE shared filter, before vs after (Qdrant 1.20.2, #11533)

every request in the batch searches the same vector field with the same filter.
1.20.2 resolves that filter once per batch instead of once per request.
control: the same batches without a filter, which should NOT change.

    python scripts/01_batch_shared_filter.py
"""

import argparse
import time
from typing import Any

import numpy as np
from qdrant_client import models

from common import (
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

COL = "batch_shared_filter"
BATCH_SIZES = [1, 6, 16, 32]
ROUNDS, WARMUP, K = 40, 5, 10

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None, help="use only the first N rows")
parser.add_argument(
    "--synthetic", type=int, default=0, help="smoke test with N random vectors"
)
parser.add_argument("--skip-upload", action="store_true", help="reuse the collection")
args = parser.parse_args()

clients = get_clients()
versions = server_versions(clients)
base, queries, payloads = load_dataset(args.limit, args.synthetic)

# two conditions on two indexed fields: 4 of 10 categories AND the longer half of the texts
median_len = int(np.median([p["text_len"] for p in payloads]))
FILTER = models.Filter(
    must=[
        models.FieldCondition(
            key="category",
            match=models.MatchAny(any=["cat_0", "cat_1", "cat_2", "cat_3"]),
        ),
        models.FieldCondition(key="text_len", range=models.Range(gte=median_len)),
    ]
)

if not args.skip_upload:
    for name, client in clients.items():
        recreate(
            client,
            COL,
            vectors_config=models.VectorParams(
                size=base.shape[1], distance=models.Distance.COSINE
            ),
        )
        client.create_payload_index(
            COL, "category", models.PayloadSchemaType.KEYWORD, wait=True
        )
        client.create_payload_index(
            COL, "text_len", models.PayloadSchemaType.INTEGER, wait=True
        )
        upload(client, COL, base, payloads)
        wait_green(client, COL)
        print(f"{name}: uploaded and indexed")

matched = clients["after"].count(COL, count_filter=FILTER, exact=True).count
print(
    f"filter matches {matched:,} of {len(base):,} points ({matched / len(base):.1%})\n"
)


def batch(size: int, round_no: int, flt):
    start = (round_no * size) % (len(queries) - size)
    return [
        models.QueryRequest(query=q.tolist(), filter=flt, limit=K)
        for q in queries[start : start + size]
    ]


# sanity: a batch must return exactly what the same searches return one by one
for name, client in clients.items():
    reqs = batch(6, 0, FILTER)
    batched = [
        [p.id for p in r.points] for r in client.query_batch_points(COL, requests=reqs)
    ]
    single = [
        [
            p.id
            for p in client.query_points(
                COL, query=r.query, query_filter=FILTER, limit=K
            ).points
        ]
        for r in reqs
    ]
    assert batched == single, f"{name}: batch and single results differ"
print("sanity check passed: batch results == single results on both servers\n")

rows, table = [], []
for mode, flt in [("shared_filter", FILTER), ("no_filter", None)]:
    for size in BATCH_SIZES:
        lat: dict[str, list[float]] = {"before": [], "after": []}
        for r in range(WARMUP + ROUNDS):
            reqs = batch(size, r, flt)
            for name, client in clients.items():  # alternate servers to spread noise
                t0 = time.perf_counter()
                client.query_batch_points(COL, requests=reqs)
                if r >= WARMUP:
                    lat[name].append((time.perf_counter() - t0) * 1000)
        row: dict[str, Any] = {
            "mode": mode,
            "batch_size": size,
            "before_p50_ms": pct(lat["before"], 50),
            "before_p95_ms": pct(lat["before"], 95),
            "after_p50_ms": pct(lat["after"], 50),
            "after_p95_ms": pct(lat["after"], 95),
        }
        row["speedup_p50"] = row["before_p50_ms"] / row["after_p50_ms"]
        rows.append(row)
        table.append(
            [
                mode,
                size,
                f"{row['before_p50_ms']:.1f}",
                f"{row['after_p50_ms']:.1f}",
                f"{row['speedup_p50']:.2f}x",
                f"{row['before_p95_ms']:.1f}",
                f"{row['after_p95_ms']:.1f}",
            ]
        )

print_table(
    [
        "mode",
        "batch",
        "before p50 ms",
        "after p50 ms",
        "speedup",
        "before p95",
        "after p95",
    ],
    table,
)
save_results(
    "01_batch_shared_filter",
    versions,
    {
        "n_points": len(base),
        "filter_matches": matched,
        "rounds": ROUNDS,
        "limit": K,
        "synthetic": bool(args.synthetic),
        "rows": rows,
    },
)
