"""Hybrid retriever: Dense FAISS + BM25 fused via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from loguru import logger

from src.config import settings
from src.ingestion.indexer import FAISSIndexer
from src.models import ChunkMetadata, RetrievedChunk
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import BM25Retriever


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> dict[str, float]:
    """
    Classic RRF over multiple ranked lists of chunk_ids.

    score(d) = sum_i  1 / (k + rank_i(d))
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(self, indexer: FAISSIndexer, bm25: BM25Retriever) -> None:
        self._dense = DenseRetriever(indexer)
        self._bm25 = bm25
        self._chunk_map: dict[str, ChunkMetadata] = {
            c.chunk_id: c for c in indexer._chunks
        }

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        rrf_k: int | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or settings.final_top_k
        rk = rrf_k or settings.rrf_k

        # Dense results
        dense_results = self._dense.retrieve(query, settings.faiss_top_k)
        dense_ranked = [meta.chunk_id for _, meta in dense_results]

        # Sparse results
        bm25_results = self._bm25.retrieve_scores(query, settings.bm25_top_k)
        bm25_ranked = [cid for _, cid in bm25_results]

        # RRF fusion
        fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked], k=rk)
        top_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:k]

        results: list[RetrievedChunk] = []
        for cid in top_ids:
            meta = self._chunk_map.get(cid)
            if meta is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=meta.chunk_id,
                    case_id=meta.case_id,
                    case_name=meta.case_name,
                    citation=meta.citation,
                    decision_date=meta.decision_date,
                    court=meta.court,
                    text=meta.text,
                    score=fused[cid],
                    pagerank_score=meta.pagerank_raw,
                    is_overruled=meta.is_overruled,
                    retrieval_method="hybrid_rrf",
                )
            )

        logger.debug(f"Hybrid RRF returned {len(results)} chunks")
        return results
