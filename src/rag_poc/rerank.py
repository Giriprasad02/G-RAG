from __future__ import annotations

from sentence_transformers import CrossEncoder

from .retrievers import DocHit


class CrossEncoderReranker:
    """
    Pointwise cross-encoder reranker.

    The cross-encoder jointly encodes (query, passage) and outputs a
    relevance score — more accurate than bi-encoder cosine similarity but
    slower, so it's applied only to the fused_top_k candidates from
    HybridRetriever.
    """

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, hits: list[DocHit], top_k: int) -> list[DocHit]:
        """
        Score all *hits* with the cross-encoder and return the *top_k*
        highest-scoring ones.

        Args:
            query: User query string.
            hits: Candidate docs from HybridRetriever.
            top_k: How many to keep after reranking.

        Returns:
            Re-scored and re-sorted list (best first), length ≤ top_k.
        """
        if not hits:
            return []

        pairs = [(query, h.text) for h in hits]
        scores = self.model.predict(pairs)

        scored = [
            DocHit(
                idx=h.idx,
                score=float(s),
                doc_id=h.doc_id,
                source=h.source,
                text=h.text,
            )
            for h, s in zip(hits, scores)
        ]
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]
