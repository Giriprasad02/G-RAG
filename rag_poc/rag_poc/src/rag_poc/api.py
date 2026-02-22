from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import AppConfig, load_config
from .rag import RAGPipeline, RagResult
from .rerank import CrossEncoderReranker
from .retrievers import HybridRetriever


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    query: str
    rerank: bool = True  # set False to skip cross-encoder (faster)


class ContextItem(BaseModel):
    doc_id: str
    source: str
    score: float
    text_preview: str


class QueryResponse(BaseModel):
    answer: str
    provider: str
    contexts: list[ContextItem]


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(config_path: str | None = None) -> FastAPI:
    """
    FastAPI application factory.

    Usage:
        uvicorn rag_poc.api:create_app --factory --reload --port 8000
    """
    cfg: AppConfig = load_config(config_path)

    # Lazy-loaded pipeline — initialised once at startup
    pipeline: RAGPipeline | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[type-arg]
        nonlocal pipeline
        retriever = HybridRetriever(cfg.paths.index_dir, cfg.models.embedder, device=cfg.models.device)
        reranker = CrossEncoderReranker(cfg.models.reranker, device=cfg.models.device)
        pipeline = RAGPipeline(retriever=retriever, reranker=reranker, llm_cfg=cfg.llm)
        yield

    app = FastAPI(
        title="RAG PoC API",
        description="Hybrid BM25 + FAISS retrieval · Cross-encoder rerank · Pluggable LLM",
        version="0.1.0",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/query", response_model=QueryResponse, tags=["rag"])
    def query(req: QueryRequest) -> QueryResponse:
        if pipeline is None:
            raise HTTPException(status_code=503, detail="Pipeline not ready.")

        result: RagResult = pipeline.answer(
            query=req.query,
            bm25_top_k=cfg.retrieval.bm25_top_k,
            faiss_top_k=cfg.retrieval.faiss_top_k,
            fused_top_k=cfg.retrieval.fused_top_k,
            rrf_k=cfg.retrieval.rrf_k,
            rerank_top_k=cfg.rag.final_top_k_context,
            use_rerank=req.rerank,
        )

        return QueryResponse(
            answer=result.answer,
            provider=result.provider,
            contexts=[
                ContextItem(
                    doc_id=h.doc_id,
                    source=h.source,
                    score=round(h.score, 6),
                    text_preview=h.text[:400],
                )
                for h in result.contexts
            ],
        )

    return app
