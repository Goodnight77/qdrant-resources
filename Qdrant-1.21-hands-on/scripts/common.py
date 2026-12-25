"""
common.py : shared helpers for the Qdrant 1.21 demo scripts

two servers, one dataset:
  BEFORE -> http://127.0.0.1:6333  (1.20.2)
  AFTER  -> http://127.0.0.1:7333  (1.21.0)

corpus  = ~118k AG News descriptions (real news, one or two sentences each)
queries = AG News titles (demo 02) and full BBC News articles (demo 03)
dense   = WordLlama, 256 dims. the weights ship inside the pip package
sparse  = TF-IDF, fitted on the corpus

the two CSV files are downloaded into data/ once (~34 MB). no API keys.
"""

import csv
import html
import json
import logging
import os
import platform
import re
import time
import urllib.request
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

BEFORE_URL = os.getenv("QDRANT_BEFORE_URL", "http://127.0.0.1:6333")
AFTER_URL = os.getenv("QDRANT_AFTER_URL", "http://127.0.0.1:7333")

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

RAW = "https://raw.githubusercontent.com"
AG_NEWS = (
    "ag_news.csv",
    f"{RAW}/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
)
BBC_NEWS = (
    "bbc_news.csv",
    f"{RAW}/suraj-deshmukh/BBC-Dataset-News-Classification/master/dataset/dataset.csv",
)

DIM = 256
SEED = 77
TOPICS = {"1": "world", "2": "sports", "3": "business", "4": "sci_tech"}


logging.getLogger("httpx").setLevel(logging.WARNING)


# ---------- servers ----------


def connect(name: str, url: str) -> QdrantClient:
    client = QdrantClient(url=url, timeout=600)
    print(f"{name} = Qdrant {client.info().version} ({url})")
    return client


def recreate(client: QdrantClient, name: str, **kwargs) -> None:
    if client.collection_exists(name):
        if os.getenv("QDRANT_DEMO_RESET") != "1":
            raise SystemExit(
                f"collection '{name}' already exists on {client.info().version} server. "
                "set QDRANT_DEMO_RESET=1 to delete it and rerun"
            )
        client.delete_collection(name)
    client.create_collection(name, **kwargs)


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
        time.sleep(0.05)
    raise TimeoutError(f"{name} not green after {timeout}s")


# ---------- data ----------


def _read_csv(file: tuple[str, str], encoding: str) -> list[list[str]]:
    path = DATA_DIR / file[0]
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        print(f"downloading {file[0]} ...")
        urllib.request.urlretrieve(file[1], path)
    with open(path, encoding=encoding, errors="replace", newline="") as f:
        return list(csv.reader(f))


def _clean(text: str) -> str:
    text = html.unescape(text.replace("\\", " ").replace("#39;", "'"))
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def load_news(limit: int | None = None) -> list[dict]:
    """AG News, one dict per article. duplicate texts are dropped, so recall is well defined."""
    seen, out = set(), []
    for topic, title, text in _read_csv(AG_NEWS, "utf-8"):
        text = _clean(text)
        if text in seen:
            continue
        seen.add(text)
        # "Oil climbs again (Reuters)" -> "Oil climbs again"
        title = re.sub(r"\s*\([^)]*\)\s*$", "", _clean(title))
        out.append({"title": title, "text": text, "topic": TOPICS[topic]})
    out = out[:limit]
    print(f"corpus: {len(out):,} news articles")
    return out


def load_long_queries(n: int) -> list[tuple[str, str]]:
    """n full BBC News articles with their section: [(text, "business"), ...]."""
    rows = _read_csv(BBC_NEWS, "cp1252")[1:]
    articles = sorted({_clean(text): section for text, section in rows}.items())
    picks = np.random.default_rng(SEED).choice(len(articles), n, replace=False)
    return [articles[i] for i in picks]


# ---------- vectors ----------


def embed(texts: list[str]) -> np.ndarray:
    import wordllama

    # the package ships its weights and tokenizer, point the loader at them
    model = wordllama.WordLlama.load(
        dim=DIM, cache_dir=Path(wordllama.__file__).parent, disable_download=True
    )
    return model.embed(texts, norm=True).astype(np.float32)


def fit_sparse(corpus: list[str]):
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(sublinear_tf=True, dtype=np.float32).fit(corpus)


def to_sparse(matrix) -> list[models.SparseVector]:
    matrix = matrix.tocsr()
    return [
        models.SparseVector(
            indices=matrix.indices[a:b].tolist(), values=matrix.data[a:b].tolist()
        )
        for a, b in zip(matrix.indptr[:-1], matrix.indptr[1:])
    ]


def brute_force_topk(base: np.ndarray, queries: np.ndarray, k: int = 10) -> np.ndarray:
    """exact cosine top-k with numpy = the ground truth we measure recall against."""
    scores = queries @ base.T
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
    return np.take_along_axis(top, order, axis=1)


# ---------- output ----------


def pct(values, p) -> float:
    return float(np.percentile(values, p))


def print_table(headers: list[str], rows: list[list]) -> None:
    cells = [[str(c) for c in r] for r in [headers, *rows]]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for n, r in enumerate(cells):
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
        if n == 0:
            print("  ".join("-" * w for w in widths))


def save_results(name: str, servers: dict[str, QdrantClient], data: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    out = {
        "meta": {
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **{f"qdrant_{k}": c.info().version for k, c in servers.items()},
            "qdrant_client": version("qdrant-client"),
            "cpu_count": os.cpu_count(),
            "machine": platform.platform(),
        },
        **data,
    }
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nsaved results/{path.name}")
