from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from .utils import ensure_dir, read_jsonl


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


@dataclass
class Corpus:
    ids: list[str]
    sources: list[str]
    texts: list[str]
    tokenized: list[list[str]]


def _tokenize(text: str) -> list[str]:
    """Whitespace tokeniser for BM25. Replace with spaCy/NLTK if desired."""
    return text.lower().split()


def load_corpus(chunks_jsonl: Path) -> Corpus:
    rows = read_jsonl(chunks_jsonl)
    ids = [r["id"] for r in rows]
    sources = [r["source"] for r in rows]
    texts = [r["text"] for r in rows]
    tokenized = [_tokenize(t) for t in texts]
    return Corpus(ids=ids, sources=sources, texts=texts, tokenized=tokenized)


# ---------------------------------------------------------------------------
# BM25 index
# ---------------------------------------------------------------------------


def build_bm25(corpus: Corpus, out_dir: Path) -> Path:
    ensure_dir(out_dir)
    bm25 = BM25Okapi(corpus.tokenized)
    p = out_dir / "bm25.pkl"
    with p.open("wb") as f:
        pickle.dump(bm25, f)
    print(f"[OK] BM25 index saved -> {p}")
    return p


# ---------------------------------------------------------------------------
# FAISS index
# ---------------------------------------------------------------------------


def build_faiss(
    corpus: Corpus,
    embedder_name: str,
    out_dir: Path,
    batch_size: int = 64,
    device: str = "cpu",
) -> tuple[Path, Path]:
    """
    Embeds all chunks with *embedder_name*, builds a FAISS IndexFlatIP
    (cosine similarity via L2-normalised inner product), and saves:

        data/indices/faiss.index   — binary FAISS index
        data/indices/meta.pkl      — {ids, sources, texts} mapping
    """
    ensure_dir(out_dir)
    model = SentenceTransformer(embedder_name, device=device)

    embs: list[np.ndarray] = []
    for i in tqdm(range(0, len(corpus.texts), batch_size), desc="Embedding"):
        batch = corpus.texts[i : i + batch_size]
        v = model.encode(batch, normalize_embeddings=True, convert_to_numpy=True)
        embs.append(v)

    X = np.vstack(embs).astype("float32")
    dim = X.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(X)

    faiss_path = out_dir / "faiss.index"
    faiss.write_index(index, str(faiss_path))

    meta_path = out_dir / "meta.pkl"
    with meta_path.open("wb") as f:
        pickle.dump(
            {"ids": corpus.ids, "sources": corpus.sources, "texts": corpus.texts}, f
        )

    print(f"[OK] FAISS index saved -> {faiss_path}  ({len(corpus.texts)} vectors, dim={dim})")
    return faiss_path, meta_path


# ---------------------------------------------------------------------------
# Build everything
# ---------------------------------------------------------------------------


def build_all(chunks_jsonl: Path, index_dir: Path, embedder_name: str, device: str = "cpu") -> None:
    corpus = load_corpus(chunks_jsonl)
    build_bm25(corpus, index_dir)
    build_faiss(corpus, embedder_name, index_dir, device=device)
    print("[OK] All indices ready.")
