"""
Integration test for the FastAPI app.
Uses a mocked RAGPipeline so no real indices are needed.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from rag_poc.rag import RagResult
from rag_poc.retrievers import DocHit


@pytest.fixture
def mock_pipeline() -> MagicMock:
    hit = DocHit(idx=0, score=0.9, doc_id="doc1_c0", source="test.txt", text="Test content here.")
    result = RagResult(answer="Test answer.", contexts=[hit], provider="stub")
    pipe = MagicMock()
    pipe.answer.return_value = result
    return pipe


def test_health_and_query(mock_pipeline: MagicMock, tmp_path):
    """Full happy-path test: /health + /query with mocked pipeline."""
    # Write a minimal config so load_config succeeds
    cfg_text = """
paths:
  raw_dir: data/raw
  processed_dir: data/processed
  index_dir: data/indices
chunking:
  chunk_size_chars: 1800
  chunk_overlap_chars: 250
retrieval:
  bm25_top_k: 40
  faiss_top_k: 40
  fused_top_k: 60
  rrf_k: 60
models:
  embedder: sentence-transformers/all-MiniLM-L6-v2
  reranker: cross-encoder/ms-marco-MiniLM-L-6-v2
  device: cpu
rag:
  final_top_k_context: 6
llm:
  provider: openrouter
"""
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(cfg_text)

    with (
        patch("rag_poc.api.HybridRetriever"),
        patch("rag_poc.api.CrossEncoderReranker"),
        patch("rag_poc.api.RAGPipeline", return_value=mock_pipeline),
    ):
        from rag_poc.api import create_app

        app = create_app(config_path=str(cfg_path))
        with TestClient(app) as client:
            # /health
            r = client.get("/health")
            assert r.status_code == 200
            assert r.json()["status"] == "ok"

            # /query
            r = client.post("/query", json={"query": "What is RAG?"})
            assert r.status_code == 200
            body = r.json()
            assert "answer" in body
            assert isinstance(body["contexts"], list)
