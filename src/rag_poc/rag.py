from __future__ import annotations

from dataclasses import dataclass

from .config import LLMCfg
from .generator import generate
from .rerank import CrossEncoderReranker
from .retrievers import DocHit, HybridRetriever


@dataclass
class RagResult:
    answer: str
    contexts: list[DocHit]
    provider: str


class RAGPipeline:
    """
    End-to-end RAG pipeline:
        1. Hybrid retrieval  (BM25 + FAISS → RRF fusion)
        2. Cross-encoder rerank
        3. LLM generation   (stub / OpenAI / Ollama)
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: CrossEncoderReranker | None,
        llm_cfg: LLMCfg,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.llm_cfg = llm_cfg

    def answer(
        self,
        query: str,
        bm25_top_k: int,
        faiss_top_k: int,
        fused_top_k: int,
        rrf_k: int,
        rerank_top_k: int,
        use_rerank: bool = True,
    ) -> RagResult:
        # 1. Retrieve
        hits: list[DocHit] = self.retriever.retrieve(
            query, bm25_top_k, faiss_top_k, fused_top_k, rrf_k
        )

        # 2. Rerank
        if self.reranker is not None and use_rerank:
            hits = self.reranker.rerank(query, hits, top_k=rerank_top_k)
        else:
            hits = hits[:rerank_top_k]

        # 3. Generate
        ans = generate(query, hits, self.llm_cfg)

        return RagResult(answer=ans, contexts=hits, provider=self.llm_cfg.provider)
