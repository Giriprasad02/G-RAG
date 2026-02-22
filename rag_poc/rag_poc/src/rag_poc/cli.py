"""
Command-line entry points (registered in pyproject.toml [project.scripts]).

    rag-ingest   — chunk raw documents → chunks.jsonl
    rag-index    — build BM25 + FAISS indices from chunks.jsonl
    rag-query    — interactive query loop (no server needed)
"""
from __future__ import annotations

import argparse
import sys

from .config import load_config
from .index_build import build_all
from .ingest import ingest_dir
from .rag import RAGPipeline
from .rerank import CrossEncoderReranker
from .retrievers import HybridRetriever


# ---------------------------------------------------------------------------
# Shared config arg
# ---------------------------------------------------------------------------


def _base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--config", default="config.yaml", help="Path to config.yaml (default: config.yaml)"
    )
    return p


# ---------------------------------------------------------------------------
# rag-ingest
# ---------------------------------------------------------------------------


def cmd_ingest(argv: list[str] | None = None) -> None:
    p = _base_parser("Ingest raw documents and produce chunks.jsonl")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    ingest_dir(
        cfg.paths.raw_dir,
        cfg.paths.processed_dir,
        cfg.chunking.chunk_size_chars,
        cfg.chunking.chunk_overlap_chars,
    )


# ---------------------------------------------------------------------------
# rag-index
# ---------------------------------------------------------------------------


def cmd_index(argv: list[str] | None = None) -> None:
    p = _base_parser("Build BM25 + FAISS indices from chunks.jsonl")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    chunks_path = cfg.paths.processed_dir / "chunks.jsonl"
    if not chunks_path.exists():
        print(f"ERROR: {chunks_path} not found — run `rag-ingest` first.")
        sys.exit(1)

    build_all(chunks_path, cfg.paths.index_dir, cfg.models.embedder, device=cfg.models.device)


# ---------------------------------------------------------------------------
# rag-query
# ---------------------------------------------------------------------------


def cmd_query(argv: list[str] | None = None) -> None:
    p = _base_parser("Interactive RAG query loop")
    p.add_argument("--query", "-q", help="Single query (skips interactive loop)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    retriever = HybridRetriever(cfg.paths.index_dir, cfg.models.embedder, device=cfg.models.device)
    reranker = CrossEncoderReranker(cfg.models.reranker, device=cfg.models.device)
    pipeline = RAGPipeline(retriever=retriever, reranker=reranker, llm_cfg=cfg.llm)

    def _run(q: str) -> None:
        result = pipeline.answer(
            query=q,
            bm25_top_k=cfg.retrieval.bm25_top_k,
            faiss_top_k=cfg.retrieval.faiss_top_k,
            fused_top_k=cfg.retrieval.fused_top_k,
            rrf_k=cfg.retrieval.rrf_k,
            rerank_top_k=cfg.rag.final_top_k_context,
        )
        print("\n" + "=" * 60)
        print(f"ANSWER [{result.provider}]\n")
        print(result.answer)
        print("\n--- Top sources ---")
        for h in result.contexts:
            print(f"  [{h.doc_id}] {h.source}  score={h.score:.4f}")
        print("=" * 60 + "\n")

    if args.query:
        _run(args.query)
        return

    print("RAG interactive mode — type 'quit' to exit.\n")
    while True:
        try:
            q = input("Query> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not q or q.lower() in {"quit", "exit", "q"}:
            break
        _run(q)
