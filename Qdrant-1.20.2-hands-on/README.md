# Qdrant 1.20.2 hands-on

Companion code for the blog post [**"Qdrant 1.20.1 + 1.20.2: The Speed Patches"**](https://mohamedarbi.xyz/posts/qdrant-1202).
Two Qdrant versions run side by side, so every demo compares before vs after:

| service | image | URL |
|---|---|---|
| `qdrant-before` | `qdrant/qdrant:v1.20.1` (override with `QDRANT_BEFORE`) | `http://127.0.0.1:6333` |
| `qdrant-after` | `qdrant/qdrant:v1.20.2` | `http://127.0.0.1:7333` |

## Data

Real OpenAI ada-002 embeddings, no API keys: a ~77k row slice of
[dbpedia-entities-openai-1M](https://huggingface.co/datasets/KShivendu/dbpedia-entities-openai-1M)
(1536 dims), as parquet with columns `_id`, `title`, `text`, `openai`.
Put the file(s) in `data/` or point `DBPEDIA_PARQUET` at them (a path or a glob).
The last 500 rows are held out as queries and never uploaded.

The dataset has no metadata, so the filter fields are derived: `category`
(10 pseudo-categories from a hash of the title), `text_len` and `first_letter`.

## Run

```bash
docker compose up -d
pip install -r requirements.txt

python scripts/01_batch_shared_filter.py
python scripts/02_hnsw_build_pipnn_vs_classic.py

# demo 03 compares against 1.20.0, because its change shipped in 1.20.1
docker compose down
QDRANT_BEFORE=v1.20.0 docker compose up -d
python scripts/03_cold_filters.py --drop-caches    # Linux, asks for sudo
```

Every script prints a small table and writes `results/<name>.json` (with both server
versions, the client version and the CPU count in `meta`).
`--limit N` uses the first N rows. `--synthetic N` swaps the parquet for random
vectors: a smoke test of the code path only, not real numbers.

## What each demo measures

| script | what it measures | result on my run |
|---|---|---|
| `01_batch_shared_filter.py` | p50/p95 latency of `query_batch_points` when every request has the same filter on the same vector, batch sizes 1/6/16/32. Control: the same batches with no filter. Checks first that batch results equal single-query results. | batch of 6: 42.2 vs 42.2 ms p50; batch of 32: 121.4 vs 114.9 ms (1.20.1 vs 1.20.2) |
| `02_hnsw_build_pipnn_vs_classic.py` | Build time of ONE large segment and recall@10 vs exact search, for PiPNN (1.20.1) and classic (1.20.2), each at `ef_construct` 100 and 400. | 40k points: PiPNN 24 s / 20 s, recall 0.972 / 0.966; classic 36 s / 53 s, recall 0.983 / 0.995 (ef_construct 100 / 400) |
| `03_cold_filters.py` (optional) | A 3-condition filter on on-disk payload indexes: first request after a restart (cold) vs repeated (warm), 1.20.0 vs 1.20.2. | not run yet |

## Charts

![Batch search with one shared filter](assets/05_batch_shared_filter_latency.png)

When every search in a batch uses the same filter, 1.20.2 is a little faster at batches of 1, 16 and 32, and the same at 6.

The diagrams and the full explanation of every result are in the [blog post](https://mohamedarbi.xyz/posts/qdrant-1202).

## Notes

- **Demo 02 needs one big segment.** PiPNN only applies to segments of 30,000+ points
  that are built from scratch, so the script forces `default_segment_number=1`, uploads
  with indexing off (`indexing_threshold=0`), then switches indexing on and times it.
  The time includes the optimizer rewriting the segment, the same work on both servers.
- **Which builder really ran?** `docker compose logs | grep "Finish main graph"` ends in
  `with PiPNN` or `with HNSW`.
- **PiPNN on 1.20.2** is opt-in: uncomment the `environment` block in `docker-compose.yml`.
- **Don't use 1.20.0 as "before" for demo 02.** It has no PiPNN, and its builds are slowed
  by the many-core regression fixed in 1.20.1 (#11343).
- **Demo 03 is only as cold as your OS.** Restarting a container does not empty the page
  cache. `--drop-caches` does (Linux). On Docker Desktop the cache lives in the VM, so
  treat those numbers as "after restart", not truly cold.
- Client URLs use `http://127.0.0.1`, not `localhost`.

## Hardware

Intel i5-11400H (6 cores / 12 threads), 16 GB RAM, Windows 11, Docker Desktop.

Always benchmark on your own embeddings.
