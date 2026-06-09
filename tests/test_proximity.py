"""Tests for proximity filter in the boolean parser."""

import pytest
from src.query.boolean_parser import parse_boolean_query


def test_proximity_match_within_window():
    pq = parse_boolean_query("contract /3 breach")
    # "contract" at pos 1, "breach" at pos 4 — distance 3 ≤ 3
    assert pq.matches("The contract showed a breach.")


def test_proximity_no_match_outside_window():
    pq = parse_boolean_query("contract /2 breach")
    # More than 2 words apart
    long_text = "The contract was signed and later an alleged breach was discovered."
    assert not pq.matches(long_text)


def test_proximity_sentence_operator():
    pq = parse_boolean_query("negligence /s duty")
    # /s treated as AND — both terms must appear
    assert pq.matches("negligence and duty are both present")
    assert not pq.matches("only negligence is mentioned here")


def test_proximity_paragraph_operator():
    pq = parse_boolean_query("strict /p liability")
    # /p treated as AND — both terms must appear
    assert pq.matches("strict liability applies to abnormally dangerous activities")
    assert not pq.matches("only strict standards apply here")


def test_proximity_multiple():
    pq = parse_boolean_query("mens /2 rea AND actus /2 reus")
    assert pq.matches("mens rea and actus reus are elements of every crime")


def test_proximity_zero_distance():
    pq = parse_boolean_query("due /1 process")
    assert pq.matches("due process requires notice")


def test_proximity_exact_boundary():
    pq = parse_boolean_query("first /3 amendment")
    # "first", "amendment" with exactly 3 words between
    text = "first word1 word2 word3 amendment protection"
    assert not pq.matches(text)  # 4 apart at this point
    text2 = "the first amendment protects speech"
    assert pq.matches(text2)  # within 3
