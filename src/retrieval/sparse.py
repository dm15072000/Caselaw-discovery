"""BM25 sparse retrieval backed by rank-bm25."""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger
from rank_bm25 import BM25Okapi

from src.config import settings
from src.models import ChunkMetadata


class BM25Retriever:
    def __init__(self) -> None:
        self._chunk_ids: list[str] = []
        self._bm25: BM25Okapi | None = None

    def build_from_corpus_file(self, path: Path | None = None) -> None:
        corpus_path = path or settings.bm25_corpus_file
        corpus: list[list[str]] = []
        with open(corpus_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                self._chunk_ids.append(rec["chunk_id"])
                corpus.append(rec["tokens"])
        self._bm25 = BM25Okapi(corpus)
        logger.info(f"BM25 index built with {len(corpus)} documents")

    def retrieve_scores(self, query: str, top_k: int | None = None) -> list[tuple[float, str]]:
        """Return list of (bm25_score, chunk_id) sorted by descending score."""
        if self._bm25 is None:
            raise RuntimeError("BM25 index not built. Call build_from_corpus_file() first.")
        k = top_k or settings.bm25_top_k
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        # Get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        results = [(float(scores[i]), self._chunk_ids[i]) for i in top_indices if scores[i] > 0]
        logger.debug(f"BM25 retrieval: {len(results)} results for '{query[:60]}'")
        return results
