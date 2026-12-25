# Qdrant 1.21 hands-on

Companion code for the blog post [**"Qdrant 1.21: PiPNN by Default, Hybrid Scores & Sparse Cuts"**](https://mohamedarbi.xyz/posts/qdrant-121).
Two Qdrant versions run side by side. Demo 01 compares them, demos 02 to 04 only need 1.21.0:

| service | image | URL |
|---|---|---|
| `qdrant-before` | `qdrant/qdrant:v1.20.2` | `http://127.0.0.1:6333` |
| `qdrant-after` | `qdrant/qdrant:v1.21.0` | `http://127.0.0.1:7333` |

## Data

Real text, no API keys. The first run downloads two CSV files (~34 MB) into `data/`:

- [AG News](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv): 118,601 unique news texts, the corpus of every demo
- [BBC News](https://github.com/suraj-deshmukh/BBC-Dataset-News-Classification): full articles, used as long queries in demo 03

Dense vectors come from [WordLlama](https://github.com/dleemiller/WordLlama) (256 dims, CPU only,
the weights ship inside the pip package). Sparse vectors are TF-IDF fitted on the corpus.

## Run

Needs Python 3.11+ (`qdrant-client` 1.21 requires it).

```bash
docker compose up -d
pip install -r requirements.txt

python scripts/01_pipnn_indexing_effort.py       # ~9 min, --repeats 1 for ~3 min
python scripts/02_hybrid_scores_and_weights.py   # ~2 min
python scripts/03_max_sparse_dims.py             # under 1 min
python scripts/04_rescoring_strategy.py          # ~1 min
```

Every script prints a table and writes `results/<name>.json` (with the server versions, the
client version and the CPU count in `meta`). `--limit N` uses the first N
articles (demos 01 to 03, and demo 01 needs at least 30,500).

## What each demo measures

| script | what it measures | result on my run |
|---|---|---|
| `01_pipnn_indexing_effort.py` | Build time of ONE large segment and recall@10 vs exact search: 1.20.2 classic, 1.21 classic, and 1.21 PiPNN at every `indexing_effort`. | defaults: 11.6 s on 1.20.2, 3.5 s on 1.21, recall 0.976 / 0.975. PiPNN `xhigh`: 13.4 s, recall 0.986 |
| `02_hybrid_scores_and_weights.py` | Find an article from its title. MRR@10 of dense, sparse, RRF and DBSF, a sweep of DBSF weights, and one result list opened up with `with_prefetch_scores`. | DBSF 0.355, RRF 0.331, sparse 0.307, dense 0.286. best weights `[0.5, 0.5]`, `[0.8, 0.2]` gives 0.318 |
| `03_max_sparse_dims.py` | Whole BBC articles as sparse queries, cut to 128 / 64 / 32 / 16 / 8 terms: overlap with the exact top 10, share of results on topic, server-side latency. | cut to 128: p95 1.52 to 0.88 ms, 79% of the exact top 10 kept, topic share unchanged |
| `04_rescoring_strategy.py` | `by_segment` vs `auto` on 8 segments: original vectors read per search, recall@10, latency. Originals on disk and in RAM. | on disk: 70 reads / 0.997 before, 10 / 0.806 with the new default, 40 / 0.994 with `oversampling=4` |

## Charts

![HNSW build time at every indexing_effort](assets/06_pipnn_build_time.png)

![Rescoring: original vectors read and recall](assets/10_rescoring_reads_recall.png)

The diagrams and the full explanation of every result are in the [blog post](https://mohamedarbi.xyz/posts/qdrant-121).

## Notes

- **Demo 01 needs one big segment.** `auto` only picks PiPNN for segments of 30,000+ points
  built from scratch, so the script forces `default_segment_number=1`, uploads with indexing
  off, then switches indexing on and times it. The time includes the optimizer rewriting the
  segment, the same work for every row.
- **Which builder really ran?** Set `QDRANT__LOG_LEVEL=debug` and look for `Finish main graph`
  in the logs. It ends in `with PiPNN` or `with HNSW`.
- **Demo 02 uses exact dense search**, so the numbers only measure the fusion. Scores that tie
  can still move RRF by about 0.001 between runs.
- **Demo 03 uses TF-IDF, not a neural sparse model.** TF-IDF spreads the weight over many terms,
  so a cut costs more overlap than with SPLADE-style vectors.
- **Demo 04 needs hardware reporting** to count reads (`QDRANT__SERVICE__HARDWARE_REPORTING=true`,
  already set in `docker-compose.yml`). Latencies are with a warm page cache, not cold disk.
- Client URLs use `http://127.0.0.1`, not `localhost`.
- Scripts refuse to delete a collection that already exists. Set `QDRANT_DEMO_RESET=1` to allow it.

## Hardware

Linux, 2 vCPUs (Intel Xeon), 8 GB RAM, official Qdrant binaries.

Always benchmark on your own embeddings.
