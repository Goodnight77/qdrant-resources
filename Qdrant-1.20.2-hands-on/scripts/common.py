"""
common.py : shared helpers for the Qdrant 1.20.2 demo scripts

two servers, one dataset:
  BEFORE -> http://127.0.0.1:6333  (1.20.1, or 1.20.0 for demo 03)
  AFTER  -> http://127.0.0.1:7333  (1.20.2)

data = cached OpenAI ada-002 embeddings (dbpedia-entities-openai-1M, 1536 dims),
read from parquet with columns _id, title, text, openai. no API keys needed.
"""

import glob
import json
import os
import platform
import time
import zlib
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

BEFORE_URL = os.getenv("QDRANT_BEFORE_URL", "http://127.0.0.1:6333")
AFTER_URL = os.getenv("QDRANT_AFTER_URL", "http://127.0.0.1:7333")

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
# one file, or a glob of parquet shards
PARQUET = os.getenv("DBPEDIA_PARQUET", str(ROOT / "data" / "*.parquet"))

DIM = 1536
N_QUERIES = 500
SEED = 77
CATEGORIES = [f"cat_{i}" for i in range(10)]


def get_clients() -> dict[str, QdrantClient]:
    return {
        "before": QdrantClient(url=BEFORE_URL, timeout=600),
        "after": QdrantClient(url=AFTER_URL, timeout=600),
    }


def server_versions(clients: dict[str, QdrantClient]) -> dict[str, str]:
    out = {name: c.info().version for name, c in clients.items()}
    print(f"before = Qdrant {out['before']} ({BEFORE_URL})")
    print(f"after  = Qdrant {out['after']} ({AFTER_URL})")
    return out


def load_dataset(limit: int | None = None, synthetic: int = 0):
    """returns (base vectors, query vectors, payloads for the base vectors).

    the last N_QUERIES rows are held out as queries and never uploaded.
    synthetic > 0 skips the parquet and makes random vectors: a smoke test for
    the code path only, the numbers it produces mean nothing.
    """
    if synthetic:
        rng = np.random.default_rng(SEED)
        vecs = rng.standard_normal((synthetic, DIM)).astype(np.float32)
        titles = [f"doc {i}" for i in range(synthetic)]
        texts = ["x" * int(n) for n in rng.integers(20, 2000, synthetic)]
    else:
        import pandas as pd

        files = sorted(glob.glob(PARQUET))
        if not files:
            raise SystemExit(
                f"no parquet found at {PARQUET}. put the dbpedia parquet in data/ "
                "or set DBPEDIA_PARQUET. (--synthetic 35000 runs a smoke test.)"
            )
        df = pd.concat(
            [
                pd.read_parquet(f, columns=["_id", "title", "text", "openai"])
                for f in files
            ],
            ignore_index=True,
        )
        if limit:
            df = df.iloc[:limit]
        vecs = np.stack(df["openai"].to_numpy()).astype(np.float32)
        titles, texts = df["title"].tolist(), df["text"].tolist()

    assert vecs.shape[1] == DIM, f"expected {DIM} dims, got {vecs.shape[1]}"
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)  # dot == cosine

    n_base = len(vecs) - N_QUERIES
    payloads = [
        {
            "title": titles[i],
            # the dataset has no metadata, so the filter fields are derived:
            # a stable pseudo-category from the title, and the text length
            "category": CATEGORIES[zlib.crc32(titles[i].encode()) % len(CATEGORIES)],
            "text_len": len(texts[i]),
        }
        for i in range(n_base)
    ]
    print(f"dataset: {n_base:,} base vectors + {N_QUERIES} queries, {DIM} dims")
    return vecs[:n_base], vecs[n_base:], payloads


def recreate(client: QdrantClient, name: str, **kwargs) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, **kwargs)


def upload(client: QdrantClient, name: str, vectors: np.ndarray, payloads=None) -> None:
    client.upload_collection(
        name,
        vectors=vectors,
        payload=payloads,
        ids=range(len(vectors)),
        batch_size=256,
        wait=True,
    )


def wait_green(
    client: QdrantClient, name: str, min_indexed: int = 0, timeout: int = 7200
):
    """block until the optimizers are done (and at least min_indexed vectors are in HNSW)."""
    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        info = client.get_collection(name)
        if (
            info.status == models.CollectionStatus.GREEN
            and (info.indexed_vectors_count or 0) >= min_indexed
        ):
            return info
        time.sleep(0.25)
    raise TimeoutError(f"{name} not green after {timeout}s")


def brute_force_topk(base: np.ndarray, queries: np.ndarray, k: int = 10) -> np.ndarray:
    """exact cosine top-k with numpy = the ground truth we measure recall against."""
    return np.argsort(-(queries @ base.T), axis=1)[:, :k]


def pct(values, p) -> float:
    return float(np.percentile(values, p))


def print_table(headers: list[str], rows: list[list]) -> None:
    cells = [[str(c) for c in r] for r in [headers, *rows]]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for n, r in enumerate(cells):
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
        if n == 0:
            print("  ".join("-" * w for w in widths))


def save_results(name: str, versions: dict, data: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    out = {
        "meta": {
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "qdrant_before": versions["before"],
            "qdrant_after": versions["after"],
            "qdrant_client": version("qdrant-client"),
            "cpu_count": os.cpu_count(),
            "machine": platform.platform(),
        },
        **data,
    }
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"\nsaved results/{path.name}")
