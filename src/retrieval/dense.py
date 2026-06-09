"""Dense FAISS retrieval."""

from __future__ import annotations

import numpy as np
from loguru import logger

from src.config import settings
from src.ingestion.embedder import get_embedder
from src.ingestion.indexer import FAISSIndexer
from src.models import ChunkMetadata


class DenseRetriever:
    def __init__(self, indexer: FAISSIndexer) -> None:
        self._indexer = indexer
        self._embedder = get_embedder()

    def retrieve(self, query: str, top_k: int | None = None) -> list[tuple[float, ChunkMetadata]]:
        k = top_k or settings.faiss_top_k
        qvec = self._embedder.embed_one(query)
        results = self._indexer.search(qvec, k)
        logger.debug(f"Dense retrieval: {len(results)} results for '{query[:60]}'")
        return results
