from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------


@dataclass
class PathsCfg:
    raw_dir: Path
    processed_dir: Path
    index_dir: Path


@dataclass
class ChunkingCfg:
    chunk_size_chars: int
    chunk_overlap_chars: int


@dataclass
class RetrievalCfg:
    bm25_top_k: int
    faiss_top_k: int
    fused_top_k: int
    rrf_k: int


@dataclass
class ModelsCfg:
    embedder: str
    reranker: str
    device: str


@dataclass
class RagCfg:
    final_top_k_context: int


@dataclass
class LLMCfg:
    provider: str           # "openrouter" | "openai" | "ollama" | "stub"
    # OpenRouter
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_site_url: str = ""
    openrouter_site_name: str = ""
    # OpenAI
    openai_model: str = "gpt-4o-mini"
    # Ollama
    ollama_model: str = "llama3"
    ollama_base_url: str = "http://localhost:11434"
    # Shared
    max_tokens: int = 1024
    temperature: float = 0.2


@dataclass
class AppConfig:
    paths: PathsCfg
    chunking: ChunkingCfg
    retrieval: RetrievalCfg
    models: ModelsCfg
    rag: RagCfg
    llm: LLMCfg


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load YAML config. Falls back to RAG_CONFIG_PATH env var, then 'config.yaml'."""
    if path is None:
        path = os.environ.get("RAG_CONFIG_PATH", "config.yaml")
    path = Path(path)
    data = yaml.safe_load(path.read_text())

    p = data["paths"]
    c = data["chunking"]
    r = data["retrieval"]
    m = data["models"]
    g = data["rag"]
    lm = data.get("llm", {})

    return AppConfig(
        paths=PathsCfg(
            raw_dir=Path(p["raw_dir"]),
            processed_dir=Path(p["processed_dir"]),
            index_dir=Path(p["index_dir"]),
        ),
        chunking=ChunkingCfg(
            chunk_size_chars=int(c["chunk_size_chars"]),
            chunk_overlap_chars=int(c["chunk_overlap_chars"]),
        ),
        retrieval=RetrievalCfg(
            bm25_top_k=int(r["bm25_top_k"]),
            faiss_top_k=int(r["faiss_top_k"]),
            fused_top_k=int(r["fused_top_k"]),
            rrf_k=int(r["rrf_k"]),
        ),
        models=ModelsCfg(
            embedder=m["embedder"],
            reranker=m["reranker"],
            device=m.get("device", "cpu"),
        ),
        rag=RagCfg(final_top_k_context=int(g["final_top_k_context"])),
        llm=LLMCfg(
            provider=lm.get("provider", "openrouter"),
            openrouter_model=lm.get("openrouter_model", "meta-llama/llama-3.3-70b-instruct"),
            openrouter_base_url=lm.get("openrouter_base_url", "https://openrouter.ai/api/v1"),
            openrouter_site_url=lm.get("openrouter_site_url", ""),
            openrouter_site_name=lm.get("openrouter_site_name", ""),
            openai_model=lm.get("openai_model", "gpt-4o-mini"),
            ollama_model=lm.get("ollama_model", "llama3"),
            ollama_base_url=lm.get("ollama_base_url", "http://localhost:11434"),
            max_tokens=int(lm.get("max_tokens", 1024)),
            temperature=float(lm.get("temperature", 0.2)),
        ),
    )
