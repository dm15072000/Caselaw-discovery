"""Build and persist FAISS index + JSONL metadata + BM25 corpus."""

from __future__ import annotations

import json

import faiss
import numpy as np
from loguru import logger
from tqdm import tqdm

from src.config import settings
from src.ingestion.embedder import get_embedder
from src.models import ChunkMetadata


class FAISSIndexer:
    """Builds a flat inner-product FAISS index (vectors must be L2-normalised)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self._chunks: list[ChunkMetadata] = []

    def add(self, chunks: list[ChunkMetadata], vectors: np.ndarray) -> None:
        if len(chunks) == 0:
            return
        self.index.add(vectors)
        self._chunks.extend(chunks)

    def save(self) -> None:
        faiss.write_index(self.index, str(settings.faiss_index_file))
        with open(settings.metadata_file, "w", encoding="utf-8") as fh:
            for chunk in self._chunks:
                fh.write(chunk.model_dump_json() + "\n")
        logger.info(
            f"Saved FAISS index ({self.index.ntotal} vectors) → {settings.faiss_index_file}"
        )
        logger.info(f"Saved metadata ({len(self._chunks)} chunks) → {settings.metadata_file}")

    @classmethod
    def load(cls) -> "FAISSIndexer":
        emb = get_embedder()
        obj = cls(emb.dim)
        obj.index = faiss.read_index(str(settings.faiss_index_file))
        with open(settings.metadata_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    obj._chunks.append(ChunkMetadata.model_validate_json(line))
        logger.info(
            f"Loaded FAISS index ({obj.index.ntotal} vectors) + "
            f"{len(obj._chunks)} chunk metadata records"
        )
        return obj

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[float, ChunkMetadata]]:
        """Return list of (score, ChunkMetadata) sorted by descending score."""
        qv = query_vec.reshape(1, -1).astype(np.float32)
        distances, indices = self.index.search(qv, min(top_k, self.index.ntotal))
        results: list[tuple[float, ChunkMetadata]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            results.append((float(dist), self._chunks[idx]))
        return results


def build_bm25_corpus(chunks: list[ChunkMetadata]) -> None:
    """Write tokenised BM25 corpus to JSONL for later loading."""
    with open(settings.bm25_corpus_file, "w", encoding="utf-8") as fh:
        for chunk in chunks:
            record = {
                "chunk_id": chunk.chunk_id,
                "tokens": chunk.text.lower().split(),
            }
            fh.write(json.dumps(record) + "\n")
    logger.info(f"BM25 corpus written → {settings.bm25_corpus_file}")


def build_citation_edges(cases: list) -> None:  # cases: list[CaseDocument]
    """Write citation edges (source → target) to JSONL."""
    with open(settings.citations_file, "w", encoding="utf-8") as fh:
        for doc in cases:
            src = doc.primary_citation
            for ref in doc.cites_to:
                edge = {"source": src, "target": ref.cite, "source_id": doc.id}
                fh.write(json.dumps(edge) + "\n")
    logger.info(f"Citation edges written → {settings.citations_file}")


def build_full_index(cases: list, batch_size: int = 256) -> FAISSIndexer:
    """Embed all chunks from a list of CaseDocuments and build the FAISS index."""
    from src.ingestion.chunker import chunk_case

    embedder = get_embedder()
    indexer = FAISSIndexer(embedder.dim)
    all_chunks: list[ChunkMetadata] = []

    for doc in cases:
        all_chunks.extend(chunk_case(doc))

    logger.info(f"Total chunks to embed: {len(all_chunks)}")

    for start in tqdm(range(0, len(all_chunks), batch_size), desc="Embedding"):
        batch = all_chunks[start : start + batch_size]
        texts = [c.text for c in batch]
        vecs = embedder.embed(texts)
        indexer.add(batch, vecs)

    indexer.save()
    build_bm25_corpus(all_chunks)
    build_citation_edges(cases)
    return indexer
