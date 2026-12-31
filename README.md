<div align="center">
<img src="assets/qdrant_logo.svg" alt="Awesome Qdrant Resources" width="175px">

<h1>Awesome Qdrant Resources</h1>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/community-curated-DC244C" alt="Community curated">
  <a href="https://awesome.re"><img src="https://awesome.re/badge.svg" alt="Awesome"></a>
  <a href="#"><img src="https://img.shields.io/github/last-commit/Goodnight77/qdrant-resources" alt="GitHub last commit"></a>
  <a href="https://discord.gg/qdrant"><img src="https://img.shields.io/badge/Discord-Qdrant%20Community-blueviolet" alt="Discord"></a>
  <a href="https://twitter.com/qdrant_engine"><img src="https://img.shields.io/badge/Twitter-@qdrant_engine-blue" alt="Twitter"></a>
</p>

<p>
    <strong>✨ A community-curated collection of tutorials, projects, integrations, benchmarks, articles, and practical resources for building with Qdrant.</strong>
</p>

<p>
    <strong>Unofficial and community-maintained, not affiliated with Qdrant.</strong>
</p>

<div align="center">
  <h3>
    <a href="#about-this-collection">About</a> |
    <a href="#getting-started">Getting Started</a> |
    <a href="#official-qdrant-links">Official Qdrant Links</a> |
    <a href="#tutorials">Tutorials</a> |
    <a href="#projects">Projects</a> |
    <a href="ARTICLES.md">Articles</a> |
    <a href="#integrations">Integrations</a> |
    <a href="#contributing">Contributing</a>
  </h3>
</div>

</div>

## About This Collection

Awesome Qdrant Resources brings together practical learning materials for Qdrant—from foundational tutorials to hybrid search, quantization, embeddings, integrations, scaling, and production operations.

Whether you're exploring vector search for the first time or improving an existing Qdrant deployment, this collection is designed to help you find useful, working examples quickly.


## Getting Started

New to Qdrant? Here's how to get started:

1. **First time with Qdrant?** Start with our [Qdrant 101 tutorial](Qdrant-101/qdrant_101_tutorial.ipynb) - **✅ Ready!**
2. **Text chunking with Qdrant?** Try the [Chonkie Integration](chonkie/Chonkie_Qdrant_Handshake_READY.ipynb) - **✅ Ready!**
3. **Multimodal Search?** Check out [Gemini Embeddings](Gemini-embeddings/) - **✅ Ready!**
4. **Efficient Embeddings?** Learn about [Matryoshka MRL](Matryoshka-MRL/) - **✅ Ready!**
5. **Vector Compression?** Read about [Google TurboQuant](TurboQuant/) - **✅ Ready!**
6. **Quantization tradeoffs?** Compare them in the [Quantization Face-Off](Quantization-FaceOff/) - **✅ Ready!**
7. **Exploring Qdrant 1.19?** Run the [Qdrant 1.19 hands-on demos](Qdrant-1.19-hands-on/) - **✅ Ready!**
8. **Multi-tenant collections?** Read the [Multitenancy Playbook](Multitenancy-Playbook/) - **✅ Ready!**
9. **Embedding without external API calls?** See [FastEmbed Cloud Inference](FastEmbed-Cloud-Inference/) - **✅ Ready!**
10. **Filtered search at low selectivity?** Benchmark [ACORN vs filtered HNSW](ACORN-HNSW/) - **✅ Ready!**
11. **Hybrid search in Go?** Try [bm25-go-hybrid](bm25-go-hybrid/) - **✅ Ready!**
12. **Exploring Qdrant 1.20?** Run the [Qdrant 1.20 hands-on demos](Qdrant-1.20-hands-on/) - **✅ Ready!**
13. **What changed in 1.20.1 and 1.20.2?** Compare both versions side by side in the [Qdrant 1.20.2 hands-on](Qdrant-1.20.2-hands-on/) - **✅ Ready!**
14. **What is new in 1.21?** Measure PiPNN, hybrid prefetch scores, `max_sparse_dims` and per-shard rescoring in the [Qdrant 1.21 hands-on](Qdrant-1.21-hands-on/) - **✅ Ready!**
15. **Using Haystack?** Plug Qdrant Cloud into a pipeline with [Haystack + Qdrant](haystack-qdrant/) - **✅ Ready!**

<hr>

## Official Qdrant Links

- [Qdrant Homepage](https://qdrant.tech/?utm_medium=referral&utm_source=stars&utm_campaign=devrel&utm_content=mohammed-arbi)
- [Qdrant Documentation](https://qdrant.tech/documentation/?utm_medium=referral&utm_source=stars&utm_campaign=devrel&utm_content=mohammed-arbi)
- [Qdrant Cloud Sign Up](https://cloud.qdrant.io/signup?utm_medium=referral&utm_source=stars&utm_campaign=devrel&utm_content=mohammed-arbi)
- [Subscribe to the Qdrant Newsletter](https://qdrant.tech/subscribe/?utm_medium=referral&utm_source=stars&utm_campaign=devrel&utm_content=mohammed-arbi)

<hr>

## Tutorials

### ✅ **Ready to Use**
- **[Chonkie Integration](chonkie/)** - Complete text chunking tutorial with Qdrant handshake
- **[Qdrant-101](Qdrant-101/)** - Foundational Qdrant concepts and getting started  
- **[Gemini Embeddings](Gemini-embeddings/)** - Multimodal Semantic Search with Gemini 2
- **[Matryoshka MRL](Matryoshka-MRL/)** - Matryoshka Representation Learning (MRL) concepts
- **[TurboQuant](TurboQuant/)** - High-recall vector quantization and memory-efficient search
- **[Qdrant 1.19 Hands-On](Qdrant-1.19-hands-on/)** - Runnable demos for Turbo4, memory tiers, prefix matching, and parallel scrolling
- **[Qdrant 1.20 Hands-On](Qdrant-1.20-hands-on/)** - Runnable demos for BM25 on full-text indexes, the code tokenizer, per-element nested indexes, and turbo16/turbo8
- **[Qdrant 1.20.2 Hands-On](Qdrant-1.20.2-hands-on/)** - 1.20.1 and 1.20.2 running side by side, so every demo compares before vs after
- **[Qdrant 1.21 Hands-On](Qdrant-1.21-hands-on/)** - 1.20.2 and 1.21.0 side by side: PiPNN + `indexing_effort`, prefetch scores, weighted DBSF, `max_sparse_dims`, `rescoring_strategy`
- **[Haystack + Qdrant](haystack-qdrant/)** - Qdrant Cloud integration with semantic retrieval and metadata filtering
- **[FastEmbed Cloud Inference](FastEmbed-Cloud-Inference/)** - Embedding models alongside Qdrant with no external API calls: FastEmbed, a local sidecar, and Qdrant Cloud's built-in inference, benchmarked on real data

### 🚧 **Coming Soon**
- **[RAG Applications](RAG/)** - RAG resources and the practical [Just-RAG implementation](https://github.com/Goodnight77/Just-RAG)
- **Agent Workflows** - LangGraph implementations (in development)
- **Image Recommendations** - Computer vision search systems (planned)
- **Embeddings** - Matryoshka embeddings and advanced strategies (in development)


<hr>

## Projects

| Status | Project | Description | Key Features |
| --- | --- | --- | --- |
| ✅ | **[Quantization Face-Off](Quantization-FaceOff/)** | Head-to-head benchmark of Qdrant quantization (f32 / SQ / PQ / BQ) on 1M-scale text embeddings | Recall vs latency vs RAM, rescoring sweeps, cost analysis, W&B telemetry |
| ✅ | **[Chonkie Integration](chonkie/)** | Text chunking with seamless Qdrant integration | Multiple chunking strategies, performance comparison |
| ✅ | **[Qdrant 1.19 Hands-On](Qdrant-1.19-hands-on/)** | Runnable examples for the Qdrant 1.19 release | Turbo4, memory tiers, prefix filters, parallel scrolling |
| ✅ | **[Qdrant 1.20 Hands-On](Qdrant-1.20-hands-on/)** | Runnable examples for the Qdrant 1.20 release | BM25 without sparse vectors, code tokenizer, per-element indexes, turbo16/turbo8 |
| ✅ | **[Qdrant 1.20.2 Hands-On](Qdrant-1.20.2-hands-on/)** | Before/after demos for the 1.20.1 and 1.20.2 patch releases | Two Qdrant versions side by side, one command per demo |
| ✅ | **[Qdrant 1.21 Hands-On](Qdrant-1.21-hands-on/)** | Measured demos for the 1.21 features | Two Qdrant versions side by side, one command per demo |
| ✅ | **[Multitenancy Playbook](Multitenancy-Playbook/)** | Shared tenant indexing, tiered shards, and per-tenant IDF in Qdrant 1.19 | Docker benchmarks of latency and recall, BM25/IDF ranking comparisons, decision framework |
| ✅ | **[FastEmbed Cloud Inference](FastEmbed-Cloud-Inference/)** | CPU/GPU/Qdrant Cloud embedding benchmarks on real data, no external API calls | Real-data indexing throughput, query latency, retrieval quality (hit-rate@10, MRR@10) across three deployment patterns |
| ✅ | **[ACORN vs Filtered HNSW](ACORN-HNSW/)** | Benchmark of Qdrant 1.16's ACORN search against vanilla filtered HNSW across filter selectivity from 0.1% to 90% | Recall@10 and latency vs selectivity, `hnsw_ef` sweep, charts from raw results |
| 🚧 | **Image Recommendations** | Image similarity search systems (in development) | Computer vision, embeddings, similarity search |
| 🚧 | **Agent Workflows** | AI agent implementations (planned) | LangGraph, agentic RAG, vector memory |

<hr>

## Integrations

| Status | Integration | Description | Tutorial |
| --- | --- | --- | --- |
| ✅ | **Chonkie** | Advanced text chunking with Qdrant handshake | [Tutorial](chonkie/Chonkie_Qdrant_Handshake_READY.ipynb) |
| ✅ | **FastEmbed** | Fast, lightweight embedding library | [Guide + benchmarks](FastEmbed-Cloud-Inference/) |
| ✅ | **bm25-go-hybrid** | Dense + sparse (BM25) hybrid search in Go, using a FastEmbed-compatible sparse encoder | [Demo](bm25-go-hybrid/) |
| ✅ | **Haystack** | Qdrant Cloud as vector database inside a Haystack pipeline, with payload indexing and metadata filtering | [Tutorial](haystack-qdrant/) |
| 🚧 | **LangChain** | Python framework for LLM applications | Coming Soon |
| 🚧 | **LlamaIndex** | Data framework for LLM applications | Coming Soon |

<hr>

## Articles

Blog posts behind these tutorials, plus deep dives with no repo counterpart — see [ARTICLES.md](ARTICLES.md) for the full, ordered index.

<hr>

## Qdrant Skills

Agent skills for Qdrant vector search: scaling, performance optimization, search quality, monitoring, deployment, model migration, version upgrades, and SDK usage across Python, TypeScript, Rust, Go, .NET, and Java.

- Repository: [qdrant/skills](https://github.com/qdrant/skills)
- Scope: practical workflows for building, operating, and upgrading Qdrant-backed applications
- Use cases: retrieval quality tuning, operational monitoring, production deployment, and SDK-specific implementation guidance

<hr>

## Contributing

We welcome contributions to Awesome Qdrant Resources! 🎉

We're passionate about contributing to the community and sharing knowledge with developers exploring vector databases and Qdrant.

### How to Contribute:

Please check our [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

---

**Awesome Qdrant Resources — built with ❤️ by and for the Qdrant community.**
