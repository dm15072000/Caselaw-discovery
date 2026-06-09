"""Tests for Westlaw-style boolean query parser."""

import pytest
from src.query.boolean_parser import parse_boolean_query, ParsedQuery


def test_simple_and():
    pq = parse_boolean_query("negligence AND damages")
    assert "negligence" in pq.required
    assert "damages" in pq.required
    assert pq.excluded == []


def test_simple_or():
    pq = parse_boolean_query("negligence OR recklessness")
    assert "negligence" in pq.optional
    assert "recklessness" in pq.optional


def test_not_operator():
    pq = parse_boolean_query("contract NOT breach")
    assert "breach" in pq.excluded


def test_quoted_phrase():
    pq = parse_boolean_query('"due process" AND liberty')
    assert "due process" in pq.phrases
    assert "liberty" in pq.required


def test_proximity_operator():
    pq = parse_boolean_query("contract /5 damages")
    assert len(pq.proximity) == 1
    t1, t2, n = pq.proximity[0]
    assert n == 5
    assert set([t1, t2]) == {"contract", "damages"}


def test_paragraph_proximity():
    pq = parse_boolean_query("negligence /p causation")
    # /p is treated as AND — terms should be required
    assert "negligence" in pq.required or "negligence" in pq.optional
    assert "causation" in pq.required or "causation" in pq.optional


def test_matches_simple():
    pq = parse_boolean_query("negligence AND damages")
    assert pq.matches("The defendant's negligence caused significant damages.")
    assert not pq.matches("The defendant's negligence was minor.")


def test_matches_exclusion():
    pq = parse_boolean_query("contract NOT oral")
    assert pq.matches("The written contract was enforceable.")
    assert not pq.matches("The oral contract was unenforceable.")


def test_matches_phrase():
    pq = parse_boolean_query('"proximate cause"')
    assert pq.matches("The court held that proximate cause was established.")
    assert not pq.matches("The court discussed cause and effect.")


def test_matches_proximity():
    pq = parse_boolean_query("contract /3 breach")
    # "contract" at pos 1, "breach" at pos 4 — distance 3 ≤ 3
    assert pq.matches("The contract showed a breach.")
    assert not pq.matches("contract was signed; years later a breach occurred far away")


def test_to_query_string():
    pq = parse_boolean_query('"due process" AND liberty NOT prison')
    qs = pq.to_query_string()
    assert "liberty" in qs
    assert "due process" in qs
    assert "prison" not in qs  # excluded terms not in query string


def test_complex_query():
    pq = parse_boolean_query('("first amendment" OR "free speech") AND government NOT prior-restraint')
    assert "first amendment" in pq.phrases or "free speech" in pq.phrases
    assert "government" in pq.required
