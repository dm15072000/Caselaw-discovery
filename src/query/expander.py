"""
Query expansion: three parallel strategies.

1. LLM rewriting via Groq / Anthropic
2. Legal ontology term mapping (Black's Law Dictionary)
3. Westlaw-style boolean parser
"""

from __future__ import annotations

import asyncio
from typing import Optional

from loguru import logger

from src.config import settings
from src.models import ExpandedQuery
from src.query.boolean_parser import ParsedQuery, parse_boolean_query
from src.query.ontology import expand_legal_terms


# ── LLM rewriting ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are a legal research assistant. "
    "Rewrite the user's query to be more precise for legal case retrieval. "
    "Include relevant legal terminology, statutes, and doctrine names. "
    "Return ONLY the rewritten query, no explanation."
)


def _llm_rewrite_groq(query: str) -> str:
    from groq import Groq  # type: ignore

    client = Groq(api_key=settings.groq_api_key)
    resp = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
        max_tokens=200,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


def _llm_rewrite_anthropic(query: str) -> str:
    import anthropic  # type: ignore

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    msg = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=200,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": query}],
    )
    return msg.content[0].text.strip()


def llm_rewrite(query: str) -> Optional[str]:
    """Call the configured LLM backend to rewrite the query."""
    try:
        if settings.llm_backend == "groq":
            return _llm_rewrite_groq(query)
        return _llm_rewrite_anthropic(query)
    except Exception as exc:
        logger.warning(f"LLM rewrite failed: {exc}")
        return None


# ── Orchestrator ──────────────────────────────────────────────────────────────

def expand_query(query: str) -> ExpandedQuery:
    """
    Run three expansion strategies and merge results.

    1. LLM rewriting
    2. Ontology term expansion
    3. Boolean parser (extracts structured terms)
    """
    # Strategy 2 & 3 are cheap — run immediately
    ontology_terms = expand_legal_terms(query)
    parsed: ParsedQuery = parse_boolean_query(query)

    # Strategy 1 — LLM (may be skipped if API key missing)
    llm_result: Optional[str] = None
    if settings.enable_query_expansion and (settings.groq_api_key or settings.anthropic_api_key):
        llm_result = llm_rewrite(query)

    # Merge all signal terms for hybrid retrieval
    all_terms: list[str] = list(
        dict.fromkeys(  # preserve order, dedupe
            [query]
            + ([llm_result] if llm_result else [])
            + ontology_terms
            + parsed.required
            + parsed.optional
            + parsed.phrases
        )
    )

    logger.debug(
        f"Query expanded: ontology={len(ontology_terms)} terms, "
        f"boolean_required={len(parsed.required)}, llm={'yes' if llm_result else 'no'}"
    )

    return ExpandedQuery(
        original=query,
        llm_rewritten=llm_result,
        ontology_terms=ontology_terms,
        boolean_query=parsed.to_query_string() or None,
        all_terms=all_terms,
    )
