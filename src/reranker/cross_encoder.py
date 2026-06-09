"""
Cross-encoder reranker (ms-marco-MiniLM-L-6-v2) blended with PageRank
and overruled case penalty.

Final score = (1 - pagerank_weight) * ce_score_normalised
            + pagerank_weight * pagerank_score_normalised
            - overruled_penalty  (if is_overruled)
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from sentence_transformers import CrossEncoder

from src.config import settings
from src.models import RetrievedChunk


class Reranker:
    def __init__(self) -> None:
        logger.info(f"Loading cross-encoder: {settings.reranker_model}")
        self._ce = CrossEncoder(settings.reranker_model)

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return chunks

        k = top_k or settings.reranker_top_k
        candidates = chunks[: k]  # only rerank top-k from hybrid

        pairs = [(query, c.text) for c in candidates]
        ce_scores: np.ndarray = self._ce.predict(pairs)  # shape (N,)

        # Normalise CE scores to [0, 1]
        ce_min, ce_max = ce_scores.min(), ce_scores.max()
        if ce_max > ce_min:
            ce_norm = (ce_scores - ce_min) / (ce_max - ce_min)
        else:
            ce_norm = np.ones_like(ce_scores)

        # Normalise PageRank scores
        pr_scores = np.array([c.pagerank_score for c in candidates], dtype=np.float32)
        pr_min, pr_max = pr_scores.min(), pr_scores.max()
        if pr_max > pr_min:
            pr_norm = (pr_scores - pr_min) / (pr_max - pr_min)
        else:
            pr_norm = np.zeros_like(pr_scores)

        pw = settings.pagerank_weight
        penalty = settings.overruled_penalty

        final_scores: list[float] = []
        for i, chunk in enumerate(candidates):
            score = (1 - pw) * float(ce_norm[i]) + pw * float(pr_norm[i])
            if chunk.is_overruled:
                score -= penalty
            final_scores.append(score)

        # Sort by final score descending
        ranked = sorted(
            zip(final_scores, candidates),
            key=lambda x: x[0],
            reverse=True,
        )

        result: list[RetrievedChunk] = []
        for final_score, chunk in ranked:
            reranked = chunk.model_copy(update={"score": final_score})
            result.append(reranked)

        logger.debug(f"Reranker: {len(result)} chunks reranked")
        return result


# Singleton
_reranker: Reranker | None = None


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker
