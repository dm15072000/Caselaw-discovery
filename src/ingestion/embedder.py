"""Sentence-transformer embedder (law-ai/InLegalBERT)."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger

from src.config import settings


class Embedder:
    def __init__(self) -> None:
        logger.info(f"Loading embedding model: {settings.embed_model}")
        self._model = SentenceTransformer(
            settings.embed_model,
            device=settings.embed_device,
        )
        self.dim: int = self._model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dim: {self.dim}")

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return float32 numpy array of shape (N, dim)."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=settings.embed_batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


# Module-level singleton (lazy)
_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
