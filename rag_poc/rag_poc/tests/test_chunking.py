import pytest
from rag_poc.chunking import chunk_text


def test_empty_string():
    assert chunk_text("", 100, 20) == []


def test_single_chunk():
    text = "Hello world"
    chunks = chunk_text(text, 100, 20)
    assert chunks == ["Hello world"]


def test_multiple_chunks():
    text = "a" * 200
    chunks = chunk_text(text, 100, 20)
    # step = chunk_size - overlap = 80 → chunks at [0:100], [80:180], [160:200] = 3
    assert len(chunks) == 3
    assert all(len(c) <= 100 for c in chunks)


def test_overlap_produces_shared_content():
    text = "ABCDEFGHIJ" * 20  # 200 chars
    chunks = chunk_text(text, 100, 20)
    # The overlap means end of chunk 0 == start of chunk 1
    assert chunks[0][-20:] == chunks[1][:20]


def test_whitespace_only_returns_empty():
    assert chunk_text("   \n\t  ", 100, 10) == []
