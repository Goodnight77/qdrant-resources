"""
Demo B : hybrid search you can debug (with_prefetch_scores) and tune (weighted DBSF)

the task: given only the TITLE of a news article, find its text. titles are not
uploaded as vectors, so every query has exactly one right answer.
the weight is picked on one half of the queries and scored on the other half.

    python scripts/02_hybrid_scores_and_weights.py
"""

import argparse
from collections import Counter

import numpy as np
from qdrant_client import models

from common import (
    AFTER_URL,
    DIM,
    SEED,
    connect,
    embed,
    fit_sparse,
    load_news,
    print_table,
    recreate,
    save_results,
    to_sparse,
    wait_green,
)

COL = "hybrid_news"
N_QUERIES, PREFETCH, K = 2000, 50, 10
# exact dense search, so every run gives the same numbers and we only measure fusion
EXACT = models.SearchParams(exact=True)
DENSE_WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None, help="use only the first N rows")
parser.add_argument("--skip-upload", action="store_true", help="reuse the collection")
args = parser.parse_args()

client = connect("after", AFTER_URL)
news = load_news(args.limit)
# a small --limit means fewer queries: half tune the weights, half test them
N_QUERIES = min(N_QUERIES, len(news)) // 2 * 2
N_EXPLAIN = min(300, N_QUERIES // 2)
texts = [d["text"] for d in news]
tfidf = fit_sparse(texts)

if not args.skip_upload:
    recreate(
        client,
        COL,
        vectors_config={
            "dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    dense, sparse = embed(texts), to_sparse(tfidf.transform(texts))
    client.upload_points(
        COL,
        points=(
            models.PointStruct(
                id=i,
                vector={"dense": dense[i].tolist(), "sparse": sparse[i]},
                payload=d,
            )
            for i, d in enumerate(news)
        ),
        batch_size=500,
        wait=True,
    )
    wait_green(client, COL)

picks = np.random.default_rng(SEED).choice(len(news), N_QUERIES, replace=False)
titles = [news[i]["title"] for i in picks]
q_dense, q_sparse = embed(titles), to_sparse(tfidf.transform(titles))


def prefetches(qi: int) -> list[models.Prefetch]:
    return [
        models.Prefetch(
            query=q_dense[qi].tolist(), using="dense", params=EXACT, limit=PREFETCH
        ),
        models.Prefetch(query=q_sparse[qi], using="sparse", limit=PREFETCH),
    ]


def evaluate(make_request) -> np.ndarray:
    """reciprocal rank of the right article for every query (0 if not in the top 10)."""
    out = []
    for start in range(0, N_QUERIES, 50):
        block = range(start, min(start + 50, N_QUERIES))
        answers = client.query_batch_points(COL, [make_request(qi) for qi in block])
        for qi, res in zip(block, answers):
            ids = [p.id for p in res.points]
            hit = int(picks[qi])
            out.append(1 / (ids.index(hit) + 1) if hit in ids else 0.0)
    return np.array(out)


def dbsf(weights):
    return lambda qi: models.QueryRequest(
        prefetch=prefetches(qi),
        query=models.DbsfQuery(dbsf=models.Dbsf(weights=weights)),
        limit=K,
    )


rr = {
    "dense only": evaluate(
        lambda qi: models.QueryRequest(
            query=q_dense[qi].tolist(), using="dense", params=EXACT, limit=K
        )
    ),
    "sparse only": evaluate(
        lambda qi: models.QueryRequest(query=q_sparse[qi], using="sparse", limit=K)
    ),
    "RRF": evaluate(
        lambda qi: models.QueryRequest(
            prefetch=prefetches(qi),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=K,
        )
    ),
    "DBSF, no weights": evaluate(
        lambda qi: models.QueryRequest(
            prefetch=prefetches(qi),
            query=models.FusionQuery(fusion=models.Fusion.DBSF),
            limit=K,
        )
    ),
}
sweep = {w: evaluate(dbsf([w, round(1 - w, 2)])) for w in DENSE_WEIGHTS}

tune, test = slice(0, N_QUERIES // 2), slice(N_QUERIES // 2, None)
best = max(DENSE_WEIGHTS, key=lambda w: sweep[w][tune].mean())

rows = [
    {
        "method": name,
        "mrr_at_10": float(v[test].mean()),
        "hit_at_10": float((v[test] > 0).mean()),
    }
    for name, v in rr.items()
]
print("\nweight sweep, weights = [dense, sparse]:")
print_table(
    ["weights", "MRR@10 tuning half", "MRR@10 test half"],
    [
        [
            f"[{w}, {round(1 - w, 2)}]",
            f"{v[tune].mean():.4f}",
            f"{v[test].mean():.4f}"
            + ("  <-- picked on tuning half" if w == best else ""),
        ]
        for w, v in sweep.items()
    ],
)
print("\nall methods on the test half:")
print_table(
    ["method", "MRR@10", "hit@10"],
    [[r["method"], f"{r['mrr_at_10']:.4f}", f"{r['hit_at_10']:.4f}"] for r in rows],
)

# ---------- now look inside one fused result ----------


def explain(qi: int, limit: int = 5) -> list[dict]:
    res = client.query_points(
        COL,
        prefetch=prefetches(qi),
        query=models.DbsfQuery(dbsf=models.Dbsf(weights=[best, round(1 - best, 2)])),
        with_prefetch_scores=True,  # <-- new in 1.21
        with_payload=["title"],
        limit=limit,
    )
    return [
        {
            "id": p.id,
            "title": p.payload["title"],
            "score": p.score,
            "dense": p.prefetch[0].score if p.prefetch[0] else None,
            "sparse": p.prefetch[1].score if p.prefetch[1] else None,
        }
        for p in res.points
    ]


def show(score: float | None) -> str:
    return "  -  " if score is None else f"{score:.3f}"


def is_good_example(qi: int) -> bool:
    """right article on top, and the top 5 mixes hits of both sides and of one side only."""
    top = explain(qi)
    found = {(r["dense"] is None, r["sparse"] is None) for r in top}
    return top[0]["id"] == int(picks[qi]) and len(found) == 3


# tiny corpora may have no query that shows all three cases, then show the first one
example = next(
    (qi for qi in range(N_QUERIES // 2, N_QUERIES) if is_good_example(qi)),
    N_QUERIES // 2,
)
inside = explain(example)
print(f"\nquery: {titles[example]!r}")
print_table(
    ["fused", "dense", "sparse", "title"],
    [
        [show(r["score"]), show(r["dense"]), show(r["sparse"]), r["title"]]
        for r in inside
    ],
)

found_by: Counter = Counter()
for qi in range(N_QUERIES // 2, N_QUERIES // 2 + N_EXPLAIN):
    for r in explain(qi, K):
        found_by[
            (
                "dense only"
                if r["sparse"] is None
                else "sparse only" if r["dense"] is None else "both"
            )
        ] += 1
total = sum(found_by.values())
print(f"\nwho found the fused top 10 ({N_EXPLAIN} queries):")
for name, n in found_by.most_common():
    print(f"  {name:12} {n / total:.1%}")

save_results(
    "02_hybrid_scores_and_weights",
    {"after": client},
    {
        "n_points": len(news),
        "n_queries_tune": N_QUERIES // 2,
        "n_queries_test": N_QUERIES // 2,
        "prefetch_limit": PREFETCH,
        "best_dense_weight": best,
        "rows": rows,
        "sweep": [
            {
                "dense_weight": w,
                "mrr_tune": float(v[tune].mean()),
                "mrr_test": float(v[test].mean()),
            }
            for w, v in sweep.items()
        ],
        "example": {"query": titles[example], "top": inside},
        "found_by": {k: v / total for k, v in found_by.items()},
    },
)
