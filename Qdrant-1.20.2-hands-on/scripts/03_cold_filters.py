"""
Demo C (optional) : multi-condition filter on ON-DISK payload indexes, cold vs warm

the improvement shipped in 1.20.1, so "before" must be 1.20.0 here:

    QDRANT_BEFORE=v1.20.0 docker compose up -d
    python scripts/03_cold_filters.py --drop-caches     # Linux, asks for sudo

cold = first filtered request after the containers restart (and, with
--drop-caches, after the OS page cache is emptied). warm = the same request repeated.
without --drop-caches the "cold" number is only as cold as your OS lets it be:
a container restart does NOT empty the page cache.
"""

import argparse
import subprocess
import time

import numpy as np
from qdrant_client import models

from common import (
    ROOT,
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

COL = "cold_filters"
CYCLES, WARM_REPEATS, K = 5, 20, 10

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
parser.add_argument(
    "--synthetic", type=int, default=0, help="smoke test with N random vectors"
)
parser.add_argument("--skip-upload", action="store_true", help="reuse the collection")
parser.add_argument(
    "--drop-caches", action="store_true", help="empty the page cache (Linux, sudo)"
)
parser.add_argument(
    "--no-restart", action="store_true", help="do not restart the containers"
)
args = parser.parse_args()

clients = get_clients()
versions = server_versions(clients)
if not versions["before"].startswith("1.20.0"):
    print(
        "WARNING: 'before' should be 1.20.0, the change under test shipped in 1.20.1."
    )
base, queries, payloads = load_dataset(args.limit, args.synthetic)

lens = [p["text_len"] for p in payloads]
lo, hi = int(np.percentile(lens, 25)), int(np.percentile(lens, 75))
# three conditions, each answered from its own on-disk index
FILTER = models.Filter(
    must=[
        models.FieldCondition(
            key="category", match=models.MatchAny(any=["cat_0", "cat_1", "cat_2"])
        ),
        models.FieldCondition(key="text_len", range=models.Range(gte=lo, lte=hi)),
        models.FieldCondition(
            key="first_letter", match=models.MatchAny(any=list("abcdefghijklm"))
        ),
    ]
)

if not args.skip_upload:
    for p in payloads:
        p["first_letter"] = (p["title"][:1] or "_").lower()
    for name, client in clients.items():
        recreate(
            client,
            COL,
            vectors_config=models.VectorParams(
                size=base.shape[1], distance=models.Distance.COSINE, on_disk=True
            ),
            on_disk_payload=True,
        )
        client.create_payload_index(
            COL,
            "category",
            models.KeywordIndexParams(type="keyword", on_disk=True),
            wait=True,
        )
        client.create_payload_index(
            COL,
            "first_letter",
            models.KeywordIndexParams(type="keyword", on_disk=True),
            wait=True,
        )
        client.create_payload_index(
            COL,
            "text_len",
            models.IntegerIndexParams(type="integer", on_disk=True),
            wait=True,
        )
        upload(client, COL, base, payloads)
        wait_green(client, COL)
        print(f"{name}: uploaded and indexed")


def go_cold() -> None:
    if args.no_restart:
        return
    subprocess.run(["docker", "compose", "stop"], cwd=ROOT, check=True)
    if args.drop_caches:
        subprocess.run(
            ["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"], check=True
        )
    subprocess.run(["docker", "compose", "start"], cwd=ROOT, check=True)
    for client in clients.values():
        for _ in range(240):
            try:
                if client.get_collection(COL).status == models.CollectionStatus.GREEN:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError("server did not come back")


def timed(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1000


REQUESTS = {
    "count": lambda c, q: c.count(COL, count_filter=FILTER, exact=True),
    "filtered_search": lambda c, q: c.query_points(
        COL, query=q.tolist(), query_filter=FILTER, limit=K
    ),
}

cold: dict[tuple[str, str], list[float]] = {
    (s, r): [] for s in clients for r in REQUESTS
}
warm: dict[tuple[str, str], list[float]] = {
    (s, r): [] for s in clients for r in REQUESTS
}
for cycle in range(CYCLES):
    print(f"cycle {cycle + 1}/{CYCLES}")
    go_cold()
    q = queries[cycle]
    for req, fn in REQUESTS.items():
        for server, client in clients.items():
            cold[server, req].append(timed(lambda: fn(client, q)))
            warm[server, req] += [
                timed(lambda: fn(client, q)) for _ in range(WARM_REPEATS)
            ]

matched = clients["after"].count(COL, count_filter=FILTER, exact=True).count
rows = []
for req in REQUESTS:
    for state, data in [("cold", cold), ("warm", warm)]:
        b, a = pct(data["before", req], 50), pct(data["after", req], 50)
        rows.append(
            {
                "request": req,
                "state": state,
                "before_p50_ms": b,
                "after_p50_ms": a,
                "speedup_p50": b / a,
            }
        )

print(f"\nfilter matches {matched:,} of {len(base):,} points")
print_table(
    ["request", "state", "before p50 ms", "after p50 ms", "speedup"],
    [
        [
            r["request"],
            r["state"],
            f"{r['before_p50_ms']:.1f}",
            f"{r['after_p50_ms']:.1f}",
            f"{r['speedup_p50']:.2f}x",
        ]
        for r in rows
    ],
)
save_results(
    "03_cold_filters",
    versions,
    {
        "n_points": len(base),
        "filter_matches": matched,
        "cycles": CYCLES,
        "page_cache_dropped": args.drop_caches,
        "containers_restarted": not args.no_restart,
        "synthetic": bool(args.synthetic),
        "rows": rows,
    },
)
