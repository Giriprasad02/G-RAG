from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class DocHit:
    idx: int
    score: float
    doc_id: str
    source: str
    text: str


# ---------------------------------------------------------------------------
# Hybrid Retriever
# ---------------------------------------------------------------------------


class HybridRetriever:
    """
    Combines BM25 (sparse) and FAISS (dense) retrieval with
    Reciprocal Rank Fusion (RRF) to produce a single ranked list.
    """

    def __init__(self, index_dir: Path, embedder_name: str, device: str = "cpu") -> None:
        self.index_dir = index_dir

        # BM25
        with (index_dir / "bm25.pkl").open("rb") as f:
            self.bm25: BM25Okapi = pickle.load(f)

        # FAISS
        self.faiss_index = faiss.read_index(str(index_dir / "faiss.index"))

        # Metadata mapping
        with (index_dir / "meta.pkl").open("rb") as f:
            meta = pickle.load(f)
        self.ids: list[str] = meta["ids"]
        self.sources: list[str] = meta["sources"]
        self.texts: list[str] = meta["texts"]

        # Embedding model
        self.embedder = SentenceTransformer(embedder_name, device=device)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _bm25_scores(self, query: str) -> np.ndarray:
        toks = query.lower().split()
        return np.asarray(self.bm25.get_scores(toks), dtype=np.float32)

    def _faiss_search(self, query: str, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        q = self.embedder.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        scores, idxs = self.faiss_index.search(q, top_k)
        return scores[0], idxs[0]

    # ------------------------------------------------------------------
    # Reciprocal Rank Fusion
    # ------------------------------------------------------------------

    @staticmethod
    def rrf_fuse(rank_lists: list[list[int]], k: int = 60) -> dict[int, float]:
        """
        Reciprocal Rank Fusion (Cormack et al., 2009).

        Args:
            rank_lists: Each inner list is a ranked sequence of corpus indices.
            k: Smoothing constant (default 60 follows the original paper).

        Returns:
            Mapping from corpus index → fused score.
        """
        fused: dict[int, float] = {}
        for lst in rank_lists:
            for rank, idx in enumerate(lst):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return fused

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        bm25_top_k: int,
        faiss_top_k: int,
        fused_top_k: int,
        rrf_k: int,
    ) -> list[DocHit]:
        """
        Run hybrid retrieval and return *fused_top_k* results sorted by
        descending RRF score.
        """
        # BM25 branch
        bm25_scores = self._bm25_scores(query)
        bm25_ranked: list[int] = np.argsort(-bm25_scores)[:bm25_top_k].tolist()

        # Dense branch
        _, faiss_idxs = self._faiss_search(query, faiss_top_k)
        faiss_ranked: list[int] = faiss_idxs.tolist()

        # Fuse
        fused = self.rrf_fuse([bm25_ranked, faiss_ranked], k=rrf_k)
        top = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:fused_top_k]

        return [
            DocHit(
                idx=int(idx),
                score=float(score),
                doc_id=self.ids[idx],
                source=self.sources[idx],
                text=self.texts[idx],
            )
            for idx, score in top
        ]
