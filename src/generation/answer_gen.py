"""
Answer generation via Groq (llama-3.3-70b) or Anthropic.

Features:
- Legal research system prompt
- Inline citation enforcement
- Confidence scoring (heuristic based on top chunk scores)
- Overruled case warnings
"""

from __future__ import annotations

import re
from typing import Optional

from loguru import logger

from src.config import settings
from src.models import RAGResponse, RetrievedChunk, ExpandedQuery


_SYSTEM_PROMPT = """You are an expert legal research assistant with deep knowledge of U.S. case law.

Your task is to answer legal research questions based ONLY on the provided case excerpts.

Rules:
1. Cite every case you reference using its official citation in brackets, e.g. [1 D.C. 1].
2. If a case is marked [OVERRULED], explicitly warn the user that it is no longer good law.
3. Do NOT fabricate case names, holdings, or citations.
4. Structure your answer: (a) Direct Answer, (b) Key Cases & Holdings, (c) Analysis.
5. If the context is insufficient, say so clearly rather than guessing.
6. End with a "Confidence:" line rating your answer Low / Medium / High based on source quality.
"""


def _build_context(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for i, c in enumerate(chunks, start=1):
        overruled_tag = " [OVERRULED]" if c.is_overruled else ""
        parts.append(
            f"[Source {i}] {c.citation}{overruled_tag} | {c.case_name} | {c.decision_date}\n"
            f"{c.text}\n"
        )
    return "\n---\n".join(parts)


def _extract_confidence(answer: str) -> float:
    """Parse the 'Confidence: Low/Medium/High' line into a 0–1 float."""
    m = re.search(r"Confidence:\s*(low|medium|high)", answer, re.IGNORECASE)
    if not m:
        return 0.5
    level = m.group(1).lower()
    return {"low": 0.25, "medium": 0.6, "high": 0.9}.get(level, 0.5)


def _extract_citations(answer: str) -> list[str]:
    """Extract bracketed citations from the answer text."""
    return list(dict.fromkeys(re.findall(r"\[([^\]]+)\]", answer)))


def _generate_groq(system: str, user: str) -> str:
    from groq import Groq  # type: ignore

    client = Groq(api_key=settings.groq_api_key)
    resp = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=1024,
        temperature=0.1,
    )
    return resp.choices[0].message.content.strip()


def _generate_anthropic(system: str, user: str) -> str:
    import anthropic  # type: ignore

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    msg = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return msg.content[0].text.strip()


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    expanded: Optional[ExpandedQuery] = None,
    processing_time_ms: float = 0.0,
) -> RAGResponse:
    """Generate a grounded legal research answer from retrieved chunks."""

    overruled_warnings = [
        f"{c.citation} ({c.case_name}) is marked as overruled."
        for c in chunks
        if c.is_overruled
    ]

    if not chunks:
        return RAGResponse(
            query=query,
            expanded_query=expanded,
            retrieved_chunks=[],
            answer="No relevant case law found for this query.",
            citations_used=[],
            confidence_score=0.0,
            overruled_warnings=[],
            processing_time_ms=processing_time_ms,
        )

    context = _build_context(chunks)
    user_message = (
        f"Legal Research Query: {query}\n\n"
        f"Case Law Context:\n{context}\n\n"
        "Please provide a comprehensive legal analysis citing the cases above."
    )

    try:
        if settings.llm_backend == "groq":
            answer = _generate_groq(_SYSTEM_PROMPT, user_message)
        else:
            answer = _generate_anthropic(_SYSTEM_PROMPT, user_message)
    except Exception as exc:
        logger.error(f"Answer generation failed: {exc}")
        answer = (
            f"[Generation error: {exc}]\n\n"
            "Retrieved case excerpts:\n\n" + context
        )

    confidence = _extract_confidence(answer)
    citations_used = _extract_citations(answer)

    return RAGResponse(
        query=query,
        expanded_query=expanded,
        retrieved_chunks=chunks,
        answer=answer,
        citations_used=citations_used,
        confidence_score=confidence,
        overruled_warnings=overruled_warnings,
        processing_time_ms=processing_time_ms,
    )
