"""
Demo C : approximate sparse search, cut a long query down to its heaviest terms

queries are whole BBC articles ("find me news like this one"), the corpus is AG News.
for every cut: how many of the exact top 10 survive, are the results still on
topic, and how fast is it (server-side time, without the HTTP round trip)?

    python scripts/03_max_sparse_dims.py
"""

import argparse

import numpy as np
from qdrant_client import models

from common import (
    AFTER_URL,
    connect,
    fit_sparse,
    load_long_queries,
    load_news,
    pct,
    print_table,
    recreate,
    save_results,
    to_sparse,
    wait_green,
)

COL = "sparse_news"
N_QUERIES, ROUNDS, K = 400, 5, 10
# BBC sections that have a direct AG News topic, used for the "on topic" check
SAME_TOPIC = {"sport": "sports", "business": "business"}
CUTS = [None, 128, 64, 32, 16, 8]  # None = exact, the default

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None, help="use only the first N rows")
args = parser.parse_args()

client = connect("after", AFTER_URL)
news = load_news(args.limit)
texts = [d["text"] for d in news]
tfidf = fit_sparse(texts)

recreate(
    client,
    COL,
    vectors_config={},
    sparse_vectors_config={"text": models.SparseVectorParams()},
)
client.upload_points(
    COL,
    points=(
        models.PointStruct(id=i, vector={"text": v})
        for i, v in enumerate(to_sparse(tfidf.transform(texts)))
    ),
    batch_size=1000,
    wait=True,
)
wait_green(client, COL)

articles = load_long_queries(N_QUERIES)
queries = to_sparse(tfidf.transform([text for text, _ in articles]))
wanted = [SAME_TOPIC.get(section) for _, section in articles]
sizes = [len(q.indices) for q in queries]
print(
    f"{N_QUERIES} long queries, {int(np.median(sizes))} terms each (median), "
    f"max {max(sizes)}"
)


def weight_kept(cut: int | None) -> float:
    """share of the total query weight that sits in the dimensions we keep."""
    return float(
        np.mean([sum(sorted(q.values)[::-1][:cut]) / sum(q.values) for q in queries])
    )


def search(query: models.SparseVector, cut: int | None):
    return client.http.search_api.query_points(
        COL,
        query_request=models.QueryRequest(
            query=query,
            using="text",
            params=models.SearchParams(max_sparse_dims=cut),  # <-- new in 1.21
            limit=K,
        ),
    )


for q in queries:  # warmup
    search(q, None)

lat = {cut: np.zeros((ROUNDS, N_QUERIES)) for cut in CUTS}
top = {cut: [] for cut in CUTS}
for r in range(ROUNDS):
    for qi, q in enumerate(queries):
        for cut in CUTS:  # interleaved, so noise hits every cut equally
            res = search(q, cut)
            lat[cut][r, qi] = res.time * 1000
            if r == 0:
                top[cut].append({p.id for p in res.result.points})

rows = []
for cut in CUTS:
    per_query = np.median(lat[cut], axis=0)  # median over rounds, then percentiles
    rows.append(
        {
            "max_sparse_dims": cut,
            "kept_of_exact_top10": float(
                np.mean([len(a & b) / K for a, b in zip(top[None], top[cut])])
            ),
            "query_weight_kept": weight_kept(cut),
            "on_topic": float(
                np.mean(
                    [
                        np.mean([news[i]["topic"] == topic for i in ids])
                        for ids, topic in zip(top[cut], wanted)
                        if topic
                    ]
                )
            ),
            "p50_ms": pct(per_query, 50),
            "p95_ms": pct(per_query, 95),
            "p99_ms": pct(per_query, 99),
        }
    )
print()
print_table(
    [
        "max_sparse_dims",
        "query weight",
        "kept of exact top 10",
        "on topic",
        "p50 ms",
        "p95 ms",
        "p99 ms",
    ],
    [
        [
            r["max_sparse_dims"] or "off (exact)",
            f"{r['query_weight_kept']:.2f}",
            f"{r['kept_of_exact_top10']:.3f}",
            f"{r['on_topic']:.3f}",
            f"{r['p50_ms']:.2f}",
            f"{r['p95_ms']:.2f}",
            f"{r['p99_ms']:.2f}",
        ]
        for r in rows
    ],
)
save_results(
    "03_max_sparse_dims",
    {"after": client},
    {
        "n_points": len(texts),
        "n_queries": N_QUERIES,
        "n_queries_on_topic": sum(t is not None for t in wanted),
        "rounds": ROUNDS,
        "query_terms_median": int(np.median(sizes)),
        "query_terms_p95": int(pct(sizes, 95)),
        "query_terms_max": max(sizes),
        "rows": rows,
    },
)
client.delete_collection(COL)
