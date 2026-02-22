<p align="center">
  <h1 align="center">RAG PoC</h1>
  <p align="center">
    <strong>Production-Grade Retrieval-Augmented Generation</strong>
  </p>
  <p align="center">
    A clean, modular RAG starter kit with <strong>OpenRouter</strong> as the default LLM gateway — giving you access to 200+ models (GPT-4o, Claude, Gemini, Llama 3, Mistral, and more) via a single API key.
  </p>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#configuration">Configuration</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#testing">Testing</a> •
  <a href="#deployment">Deployment</a>
</p>

---

## Pipeline Overview

```
Query ──► BM25 (sparse)  ──┐
                            ├──► RRF Fusion ──► Cross-Encoder Rerank ──► OpenRouter LLM ──► Answer
Query ──► FAISS (dense)  ──┘
```

---

## Features

- **OpenRouter LLM** — 200+ models via one API key; swap models in `config.yaml` with no code changes
- **Hybrid Retrieval** — BM25 (sparse) + FAISS (dense) fused with Reciprocal Rank Fusion (RRF)
- **Cross-Encoder Reranking** — pointwise relevance scoring on shortlisted candidates
- **PDF + TXT Ingestion** — drop files into `data/raw/`, run one command
- **Config-Driven** — all tunable parameters live in `config.yaml`
- **FastAPI REST API** — `POST /query` endpoint with interactive Swagger UI at `/docs`
- **CLI Tools** — `rag-ingest`, `rag-index`, `rag-query` for each pipeline stage
- **Test Suite** — unit tests for chunking, RRF logic, and API (no GPU or API key required)

---

## Project Structure

```
rag_poc/
├── config.yaml                  # All parameters (model, chunking, retrieval, LLM)
├── pyproject.toml               # Dependencies + CLI entry points
├── .env.example                 # Copy to .env, add OPENROUTER_API_KEY
│
├── data/
│   ├── raw/                     # Drop your .txt / .md / .pdf files here
│   │   └── sample_rag_intro.txt # Sample document (included for quick testing)
│   ├── processed/               # Auto-generated: chunks.jsonl
│   └── indices/                 # Auto-generated: bm25.pkl, faiss.index, meta.pkl
│
├── src/rag_poc/
│   ├── config.py                # Typed config loader (dataclasses) + .env loading
│   ├── chunking.py              # Sliding-window character chunker with validation
│   ├── ingest.py                # TXT + PDF → chunks.jsonl
│   ├── index_build.py           # Build BM25 + FAISS indices
│   ├── retrievers.py            # HybridRetriever (BM25 + FAISS + RRF)
│   ├── rerank.py                # CrossEncoderReranker
│   ├── generator.py             # LLM providers (OpenRouter / OpenAI / Ollama / stub)
│   ├── rag.py                   # RAGPipeline orchestrator
│   ├── api.py                   # FastAPI app factory
│   ├── cli.py                   # rag-ingest / rag-index / rag-query
│   └── utils.py                 # JSONL I/O helpers
│
└── tests/
    ├── test_chunking.py         # Chunker unit tests
    ├── test_rrf.py              # RRF fusion unit tests
    └── test_api.py              # FastAPI integration test (mocked pipeline)
```

---

## Quickstart

### 1. Clone & Install

```bash
git clone <repo-url>
cd rag_poc

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

### 2. Set Your OpenRouter API Key

```bash
cp .env.example .env
```

Edit `.env` and add your key:

```
OPENROUTER_API_KEY=sk-or-v1-...
```

> Get a free key at [openrouter.ai/keys](https://openrouter.ai/keys) — no credit card required for free-tier models.

### 3. Add Documents

Drop `.txt`, `.md`, or `.pdf` files into `data/raw/`. A sample file is already included so you can test immediately.

### 4. Ingest → Chunk → Index

```bash
# Chunk all documents → data/processed/chunks.jsonl
rag-ingest

# Build BM25 + FAISS indices → data/indices/
rag-index
```

### 5. Start the API

```bash
uvicorn rag_poc.api:create_app --factory --reload --port 8000
```

Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 6. Query

```bash
# HTTP
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Reciprocal Rank Fusion?"}'

# CLI (no server needed)
rag-query --query "What is Reciprocal Rank Fusion?"

# Interactive CLI
rag-query
```

---

## Configuration

All parameters live in `config.yaml`:

```yaml
llm:
  provider: "openrouter"
  openrouter_model: "meta-llama/llama-3.3-70b-instruct"

chunking:
  chunk_size_chars: 1800
  chunk_overlap_chars: 250

retrieval:
  bm25_top_k: 40
  faiss_top_k: 40
  fused_top_k: 60
  rrf_k: 60

models:
  embedder: "sentence-transformers/all-MiniLM-L6-v2"
  reranker: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  device: "cpu"           # or "cuda"

rag:
  final_top_k_context: 6  # chunks passed to LLM
```

### Switching OpenRouter Models

Change `openrouter_model` in `config.yaml` — no code changes needed:

| Model | Description | Free Tier |
|---|---|---|
| `meta-llama/llama-3.3-70b-instruct` | Meta Llama 3.3 70B | ✅ |
| `google/gemini-flash-1.5` | Google Gemini Flash | ✅ |
| `mistralai/mistral-7b-instruct` | Mistral 7B | ✅ |
| `openai/gpt-4o-mini` | OpenAI GPT-4o Mini | Credits |
| `anthropic/claude-3.5-sonnet` | Anthropic Claude 3.5 Sonnet | Credits |
| `openai/gpt-4o` | OpenAI GPT-4o | Credits |

Full model list: [openrouter.ai/models](https://openrouter.ai/models)

### Alternative LLM Providers

<details>
<summary><strong>OpenAI (direct)</strong></summary>

```yaml
llm:
  provider: "openai"
  openai_model: "gpt-4o-mini"
```

```bash
echo "OPENAI_API_KEY=sk-..." >> .env
```

</details>

<details>
<summary><strong>Ollama (local — no API key)</strong></summary>

```yaml
llm:
  provider: "ollama"
  ollama_model: "llama3"
  ollama_base_url: "http://localhost:11434"
```

```bash
ollama pull llama3
ollama serve
```

</details>

<details>
<summary><strong>Stub (no LLM — for testing retrieval only)</strong></summary>

```yaml
llm:
  provider: "stub"
```

</details>

---

## Architecture

### Full Pipeline

```
raw docs (txt/pdf)
        │
        ▼
   [ ingest.py ]  character sliding-window chunker
        │
        ▼  chunks.jsonl
   [ index_build.py ]
        ├── BM25Okapi(tokenized_corpus)     →  bm25.pkl
        └── SentenceTransformer.encode()    →  faiss.index + meta.pkl
        │
        ▼  query time
   [ retrievers.py — HybridRetriever ]
        ├── BM25                            →  top-40 ranked indices
        ├── FAISS (cosine via IndexFlatIP)  →  top-40 indices
        └── RRF Fusion                      →  top-60 candidates
        │
        ▼
   [ rerank.py — CrossEncoderReranker ]
        └── ms-marco cross-encoder scores   →  top-6
        │
        ▼
   [ generator.py ]
        └── OpenRouter /chat/completions    →  answer with citations
```

### Retrieval Methods

| Method | Type | Strength |
|---|---|---|
| BM25 Okapi | Sparse | Exact keywords, domain-specific jargon |
| FAISS IndexFlatIP | Dense | Semantic similarity, paraphrases |
| RRF Fusion | Hybrid | Best of both; no score normalisation needed |
| Cross-Encoder | Rerank | Most accurate relevance; applied to shortlist only |

### RRF Formula

```
score(d) = Σᵢ  1 / (k + rankᵢ(d))
```

With `k = 60` (Cormack et al., 2009). Documents appearing high in both BM25 and FAISS lists receive the highest fused scores.

---

## Testing

Tests require **no GPU, API key, or pre-built index**:

```bash
pytest -v
```

| Test File | Tests | Coverage |
|---|---|---|
| `test_chunking.py` | 5 | Empty input, single chunk, multi-chunk count, overlap correctness, whitespace handling |
| `test_rrf.py` | 4 | Single-list fusion, agreement boost, empty input, positive scores |
| `test_api.py` | 1 | Full `/health` + `/query` happy path with mocked pipeline |

---

## Deployment

- **Indices** — Large binary files excluded from git via `.gitignore`. Store in S3/GCS and download at deploy time.
- **GPU Acceleration** — Set `models.device: "cuda"` and install `faiss-gpu` instead of `faiss-cpu`.
- **Docker** — Wrap the following in a slim Python 3.11 container:
  ```bash
  uvicorn rag_poc.api:create_app --factory --host 0.0.0.0 --port 8000
  ```
- **Scaling** — The API is stateless after index load — run multiple replicas behind a load balancer.

---

## Authors

- **Giriprasad** — Project Lead & Developer
- **Claude** (Anthropic) — AI Pair Programmer & Code Reviewer

---

## License

MIT
