# RAG PoC -- Production-Grade Retrieval-Augmented Generation

A clean, modular RAG starter kit with **OpenRouter** as the default LLM gateway -- giving you access to 200+ models (GPT-4o, Claude 3.5, Gemini, Llama 3, Mistral, and more) via a single API key.

```
Query --> BM25 (sparse)  --+
                            +--> RRF Fusion --> Cross-Encoder Rerank --> OpenRouter LLM --> Answer
      --> FAISS (dense)  --+
```

---

## Features

- **OpenRouter LLM** -- 200+ models via one API key; swap models in `config.yaml` with no code change
- **Hybrid retrieval** -- BM25 (sparse) + FAISS (dense) fused with Reciprocal Rank Fusion (RRF)
- **Cross-encoder reranking** -- pointwise relevance scoring on shortlisted candidates
- **PDF + TXT ingestion** -- drop files into `data/raw/`, run one command
- **Config-driven** -- all tunable parameters live in `config.yaml`
- **FastAPI REST API** -- `POST /query` endpoint; interactive Swagger UI at `/docs`
- **CLI tools** -- `rag-ingest`, `rag-index`, `rag-query` for each pipeline stage
- **Test suite** -- unit tests for chunking, RRF logic, and API (no GPU or API key required)

---

## Project Structure

```
rag_poc/
├── config.yaml                  # All parameters (model, chunking, retrieval, LLM)
├── pyproject.toml               # Dependencies + CLI entry points
├── .env.example                 # Copy to .env, add OPENROUTER_API_KEY
├── data/
│   ├── raw/                     # Drop your .txt / .md / .pdf files here
│   │   └── sample_rag_intro.txt # Sample document (included for quick testing)
│   ├── processed/               # Auto-generated: chunks.jsonl
│   └── indices/                 # Auto-generated: bm25.pkl, faiss.index, meta.pkl
├── src/rag_poc/
│   ├── config.py                # Typed config loader (dataclasses) + .env loading
│   ├── chunking.py              # Sliding-window character chunker with validation
│   ├── ingest.py                # TXT + PDF -> chunks.jsonl
│   ├── index_build.py           # Build BM25 + FAISS indices
│   ├── retrievers.py            # HybridRetriever (BM25 + FAISS + RRF)
│   ├── rerank.py                # CrossEncoderReranker
│   ├── generator.py             # LLM providers (OpenRouter / OpenAI / Ollama / stub)
│   ├── rag.py                   # RAGPipeline orchestrator
│   ├── api.py                   # FastAPI app factory
│   ├── cli.py                   # rag-ingest / rag-index / rag-query
│   └── utils.py                 # JSONL I/O helpers
└── tests/
    ├── test_chunking.py         # Chunker unit tests
    ├── test_rrf.py              # RRF fusion unit tests
    └── test_api.py              # FastAPI integration test (mocked pipeline)
```

---

## Quickstart

### 1. Clone & install

```bash
git clone <repo-url>
cd rag_poc

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

### 2. Set your OpenRouter API key

```bash
cp .env.example .env
```

Edit `.env` and add your key:

```
OPENROUTER_API_KEY=sk-or-v1-...
```

> Get a free key at **https://openrouter.ai/keys** -- no credit card required for free-tier models.

### 3. Add documents

Drop `.txt`, `.md`, or `.pdf` files into `data/raw/`. A sample file is already there so you can test immediately.

### 4. Ingest -> chunk -> index

```bash
# Chunk all documents -> data/processed/chunks.jsonl
rag-ingest

# Build BM25 + FAISS indices -> data/indices/
rag-index
```

### 5. Start the API

```bash
uvicorn rag_poc.api:create_app --factory --reload --port 8000
```

Swagger UI: http://127.0.0.1:8000/docs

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
  provider: "openrouter"                        # default
  openrouter_model: "meta-llama/llama-3.3-70b-instruct"  # free tier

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

---

## Switching OpenRouter Models

Change `openrouter_model` in `config.yaml` -- no code changes needed:

| Model string | Description | Free tier |
|---|---|---|
| `meta-llama/llama-3.3-70b-instruct` | Meta Llama 3.3 70B | Yes |
| `google/gemini-flash-1.5` | Google Gemini Flash | Yes |
| `mistralai/mistral-7b-instruct` | Mistral 7B | Yes |
| `openai/gpt-4o-mini` | OpenAI GPT-4o Mini | credits |
| `anthropic/claude-3.5-sonnet` | Anthropic Claude 3.5 Sonnet | credits |
| `openai/gpt-4o` | OpenAI GPT-4o | credits |

Full model list: **https://openrouter.ai/models**

---

## Alternative LLM Providers

### OpenAI (direct)

```yaml
llm:
  provider: "openai"
  openai_model: "gpt-4o-mini"
```

```bash
echo "OPENAI_API_KEY=sk-..." >> .env
```

### Ollama (local LLM -- no API key)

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

### Stub (no LLM -- for testing retrieval only)

```yaml
llm:
  provider: "stub"
```

---

## Running Tests

Tests do **not** require a GPU, API key, or pre-built index:

```bash
pytest -v
```

**10 tests**, all passing:

| Test file | Tests | What it covers |
|---|---|---|
| `test_chunking.py` | 5 | Empty input, single chunk, multi-chunk count, overlap correctness, whitespace handling |
| `test_rrf.py` | 4 | Single-list fusion, agreement boost, empty input, positive scores |
| `test_api.py` | 1 | Full `/health` + `/query` happy path with mocked pipeline |

---

## Architecture

### Full Pipeline

```
raw docs (txt/pdf)
    |
    v
[ingest.py]  chunk_text() -- character sliding window
    |
    v  chunks.jsonl
[index_build.py]
    |-- BM25Okapi(tokenized_corpus)  ->  bm25.pkl
    +-- SentenceTransformer.encode() ->  faiss.index + meta.pkl
    |
    v  at query time
[retrievers.py -- HybridRetriever]
    |-- BM25 -> top-40 ranked indices
    |-- FAISS (cosine via IndexFlatIP) -> top-40 indices
    +-- RRF fusion  ->  top-60 candidates
    |
    v
[rerank.py -- CrossEncoderReranker]
    +-- ms-marco cross-encoder scores -> top-6
    |
    v
[generator.py]
    +-- OpenRouter /api/v1/chat/completions -> answer with citations
```

### Retrieval Methods Compared

| Method | Type | Strength |
|---|---|---|
| BM25 Okapi | Sparse | Exact keywords, domain-specific jargon |
| FAISS IndexFlatIP | Dense | Semantic similarity, paraphrases |
| RRF Fusion | Hybrid | Best of both; no score normalisation needed |
| Cross-Encoder | Rerank | Most accurate relevance; applied to shortlist only |

### RRF Formula

```
score(d) = sum_i  1 / (k + rank_i(d))
```

With `k = 60` (Cormack et al., 2009). Documents appearing high in both BM25 and FAISS lists receive the highest fused scores.

---

## Bug Report -- Issues Found & Fixed

The following 9 bugs were identified during code review and fixed. All fixes have been verified with passing tests and end-to-end pipeline validation.

### Bug 1 -- `.env` file never loaded (CRITICAL)

| | |
|---|---|
| **File** | `src/rag_poc/config.py` |
| **Symptom** | `python-dotenv` was declared as a dependency in `pyproject.toml` but `load_dotenv()` was never called. API keys placed in `.env` (as instructed by the README and `.env.example`) were silently ignored, causing `OPENROUTER_API_KEY not set` errors at query time. |
| **Fix** | Added `from dotenv import load_dotenv` and `load_dotenv()` at module level in `config.py`, which is imported before any environment variable reads. |

### Bug 2 -- `rerank` API flag was a no-op (CRITICAL)

| | |
|---|---|
| **Files** | `src/rag_poc/api.py`, `src/rag_poc/rag.py` |
| **Symptom** | The `/query` endpoint accepted a `rerank: bool` parameter, but the ternary expression on line 90 was `cfg.rag.final_top_k_context if req.rerank else cfg.rag.final_top_k_context` -- both branches returned the identical value. Additionally, `RAGPipeline.answer()` always ran the cross-encoder reranker when it was not `None`, with no way to skip it per-request. Setting `rerank: false` in the API had zero effect. |
| **Fix** | Added a `use_rerank: bool = True` parameter to `RAGPipeline.answer()` that gates the reranker (`if self.reranker is not None and use_rerank`). Updated `api.py` to pass `use_rerank=req.rerank` and removed the redundant ternary. |

### Bug 3 -- Chunker infinite loop when `overlap >= chunk_size` (MEDIUM)

| | |
|---|---|
| **File** | `src/rag_poc/chunking.py` |
| **Symptom** | The sliding-window loop uses `i = max(0, j - overlap)` to advance. When `overlap >= chunk_size`, this expression never moves `i` forward (or moves it backward), causing an infinite loop that hangs the ingest process. No validation prevented this. |
| **Fix** | Added upfront validation: `chunk_size < 1` and `overlap >= chunk_size` both raise `ValueError` with a descriptive message. |

### Bug 4 -- `models.device` config ignored during indexing (MEDIUM)

| | |
|---|---|
| **Files** | `src/rag_poc/index_build.py`, `src/rag_poc/cli.py` |
| **Symptom** | `build_faiss()` created `SentenceTransformer(embedder_name)` without passing `device`, and `build_all()` had no `device` parameter. The `models.device` config value (e.g., `"cpu"` or `"cuda"`) was ignored during index building -- the embedder would auto-select whatever device was available. |
| **Fix** | Added `device: str = "cpu"` parameter to both `build_faiss()` and `build_all()`. Updated `cli.py:cmd_index` to pass `device=cfg.models.device`. |

### Bug 5 -- `models.device` config ignored at query time (MEDIUM)

| | |
|---|---|
| **Files** | `src/rag_poc/retrievers.py`, `src/rag_poc/api.py`, `src/rag_poc/cli.py` |
| **Symptom** | Same as Bug 4 but for the retrieval path. `HybridRetriever.__init__` created `SentenceTransformer(embedder_name)` without `device`. The reranker correctly used `device=cfg.models.device`, but the embedder did not. |
| **Fix** | Added `device: str = "cpu"` parameter to `HybridRetriever.__init__`. Updated all callers (`api.py`, `cli.py`) to pass `device=cfg.models.device`. |

### Bug 6 -- Invalid LLM provider silently fell back to stub (LOW)

| | |
|---|---|
| **File** | `src/rag_poc/generator.py` |
| **Symptom** | The `generate()` dispatcher's `else` branch returned `generate_stub()` for any unrecognized provider string. A typo like `provider: "openrouter "` (trailing space) or `provider: "gpt4"` would silently return stub responses with no warning, making it very difficult to debug. |
| **Fix** | The `else` branch now raises `ValueError` listing the valid providers (`ollama`, `openai`, `openrouter`, `stub`). The "stub" provider is handled explicitly. |

### Bug 7 -- `test_multiple_chunks` wrong assertion (TEST)

| | |
|---|---|
| **File** | `tests/test_chunking.py` |
| **Symptom** | The test expected `len(chunks) == 2` for a 200-character string with `chunk_size=100, overlap=20`. The correct count is 3: the window advances by `chunk_size - overlap = 80` chars, producing chunks at positions `[0:100]`, `[80:180]`, and `[160:200]`. |
| **Fix** | Changed assertion to `len(chunks) == 3`. |

### Bug 8 -- API test `TestClient` not used as context manager (TEST)

| | |
|---|---|
| **File** | `tests/test_api.py` |
| **Symptom** | The test created `client = TestClient(app)` without using it as a context manager. With modern FastAPI/Starlette, the lifespan events (which initialize the pipeline) only run inside a `with TestClient(app) as client:` block. The `pipeline` variable stayed `None`, causing `/query` to return HTTP 503. |
| **Fix** | Changed to `with TestClient(app) as client:` so the lifespan runs before requests are made. |

### Bug 9 -- Unicode characters crash on Windows (RUNTIME)

| | |
|---|---|
| **Files** | `src/rag_poc/ingest.py`, `src/rag_poc/index_build.py` |
| **Symptom** | `print()` statements used Unicode characters (checkmark `U+2713` and arrow `U+2192`) that cannot be encoded in Windows' default cp1252 console encoding, causing `UnicodeEncodeError` and crashing the ingest/index CLI commands on Windows. |
| **Fix** | Replaced Unicode characters with ASCII equivalents: `[OK]` instead of checkmark, `->` instead of arrow. |

---

## Deployment Notes

- **Indices are large binary files** -- excluded from git via `.gitignore`. Store them in S3/GCS and download at deploy time.
- **GPU acceleration:** Set `models.device: "cuda"` and install `faiss-gpu` instead of `faiss-cpu`.
- **Docker:** Wrap `uvicorn rag_poc.api:create_app --factory --host 0.0.0.0 --port 8000` in a slim Python 3.11 container.
- **Scaling:** The API is stateless after index load -- run multiple replicas behind a load balancer.

---

## License

MIT
