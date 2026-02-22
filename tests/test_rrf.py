"""Unit tests for Reciprocal Rank Fusion — no GPU / model required."""
import pytest
from rag_poc.retrievers import HybridRetriever


def test_rrf_single_list():
    fused = HybridRetriever.rrf_fuse([[0, 1, 2]], k=60)
    assert fused[0] > fused[1] > fused[2]


def test_rrf_agreement_boosts_score():
    """A doc appearing in both lists should score higher than one in only one."""
    # Doc 0 appears first in both lists; doc 1 only in list A.
    fused = HybridRetriever.rrf_fuse([[0, 1], [0, 2]], k=60)
    assert fused[0] > fused[1]
    assert fused[0] > fused[2]


def test_rrf_empty():
    assert HybridRetriever.rrf_fuse([]) == {}


def test_rrf_scores_positive():
    fused = HybridRetriever.rrf_fuse([[3, 7, 1], [1, 3, 5]], k=60)
    assert all(s > 0 for s in fused.values())
