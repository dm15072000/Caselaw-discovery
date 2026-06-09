"""Sliding-window text chunker for court opinions."""

from __future__ import annotations

from typing import Iterator

from src.config import settings
from src.models import CaseDocument, ChunkMetadata


def _word_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
) -> Iterator[tuple[int, str]]:
    """Yield (chunk_index, chunk_text) using a word-level sliding window."""
    words = text.split()
    if not words:
        return
    step = max(1, chunk_size - overlap)
    idx = 0
    chunk_num = 0
    while idx < len(words):
        chunk_words = words[idx : idx + chunk_size]
        yield chunk_num, " ".join(chunk_words)
        chunk_num += 1
        idx += step


def chunk_case(
    doc: CaseDocument,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[ChunkMetadata]:
    """Split a CaseDocument into overlapping ChunkMetadata objects."""
    cs = chunk_size or settings.chunk_size
    ov = overlap or settings.chunk_overlap

    text = doc.full_text.strip()
    if not text:
        return []

    citation = doc.primary_citation
    pagerank_raw = 0.0
    pagerank_pct = 0.0
    if doc.analysis and doc.analysis.pagerank:
        pagerank_raw = doc.analysis.pagerank.raw
        pagerank_pct = doc.analysis.pagerank.percentile

    chunks: list[ChunkMetadata] = []
    for idx, chunk_text in _word_chunks(text, cs, ov):
        chunk_id = f"{doc.id}_{idx}"
        chunks.append(
            ChunkMetadata(
                chunk_id=chunk_id,
                case_id=doc.id,
                case_name=doc.name,
                citation=citation,
                decision_date=doc.decision_date,
                court=doc.court.name,
                jurisdiction=doc.jurisdiction.name,
                chunk_index=idx,
                text=chunk_text,
                pagerank_raw=pagerank_raw,
                pagerank_percentile=pagerank_pct,
                is_overruled=False,
            )
        )
    return chunks
