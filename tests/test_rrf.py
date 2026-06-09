"""Tests for Reciprocal Rank Fusion."""

import pytest
from src.retrieval.hybrid import reciprocal_rank_fusion


def test_rrf_single_list():
    ranked = [["a", "b", "c"]]
    scores = reciprocal_rank_fusion(ranked, k=60)
    assert scores["a"] > scores["b"] > scores["c"]


def test_rrf_two_lists_agreement():
    """Items appearing in both lists should score higher."""
    l1 = ["a", "b", "c"]
    l2 = ["a", "c", "d"]
    scores = reciprocal_rank_fusion([l1, l2], k=60)
    # "a" in both → highest
    assert scores["a"] > scores["b"]
    assert scores["a"] > scores["d"]
    # "c" in both → higher than "b" (only in one)
    assert scores["c"] > scores["b"]


def test_rrf_three_lists():
    l1 = ["x", "y", "z"]
    l2 = ["y", "x", "z"]
    l3 = ["z", "x", "y"]
    scores = reciprocal_rank_fusion([l1, l2, l3], k=60)
    # All three docs appear in all three lists — check scores are positive
    assert all(scores[d] > 0 for d in ["x", "y", "z"])


def test_rrf_empty_lists():
    scores = reciprocal_rank_fusion([[], []], k=60)
    assert scores == {}


def test_rrf_k_parameter_effect():
    """Larger k reduces the spread between ranks."""
    ranked = [["a", "b", "c"]]
    scores_small_k = reciprocal_rank_fusion(ranked, k=1)
    scores_large_k = reciprocal_rank_fusion(ranked, k=100)
    spread_small = scores_small_k["a"] - scores_small_k["c"]
    spread_large = scores_large_k["a"] - scores_large_k["c"]
    assert spread_small > spread_large


def test_rrf_disjoint_lists():
    """Disjoint lists should produce independent scores."""
    l1 = ["a", "b"]
    l2 = ["c", "d"]
    scores = reciprocal_rank_fusion([l1, l2], k=60)
    # No boosting for being in multiple lists
    assert abs(scores["a"] - scores["c"]) < 1e-9  # both rank 1 in their list
    assert abs(scores["b"] - scores["d"]) < 1e-9  # both rank 2
