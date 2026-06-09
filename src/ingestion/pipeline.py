"""Top-level ingestion pipeline: parse → chunk → embed → index."""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger

from src.config import settings
from src.ingestion.indexer import FAISSIndexer, build_bm25_corpus, build_citation_edges, build_full_index
from src.ingestion.parser import iter_cases
from src.models import CaseDocument


def _load_indexed_case_ids() -> set[int]:
    """Return the set of case_ids already present in metadata.jsonl."""
    path = settings.metadata_file
    if not path.exists():
        return set()
    ids: set[int] = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    ids.add(json.loads(line)["case_id"])
                except Exception:
                    pass
    return ids


def run_ingestion(data_dir: Path | None = None, incremental: bool = True) -> FAISSIndexer:
    """
    Ingestion pipeline with optional incremental mode.

    incremental=True  → skip cases already in the index, merge new ones in.
    incremental=False → full rebuild from scratch.
    """
    from src.ingestion.chunker import chunk_case
    from src.ingestion.embedder import get_embedder
    from tqdm import tqdm

    source = data_dir or settings.data_path
    logger.info(f"Starting ingestion from: {source} (incremental={incremental})")

    all_cases: list[CaseDocument] = list(iter_cases(source))
    logger.info(f"Loaded {len(all_cases)} cases from disk")

    # ── Decide which cases to process ────────────────────────────────────────
    if incremental and settings.faiss_index_file.exists() and settings.metadata_file.exists():
        already_indexed = _load_indexed_case_ids()
        new_cases = [c for c in all_cases if c.id not in already_indexed]
        logger.info(
            f"Incremental mode: {len(already_indexed)} already indexed, "
            f"{len(new_cases)} new cases to add"
        )
        if not new_cases:
            logger.success("Nothing new to index. Rebuilding citation edges only.")
            # Still rebuild citation edges and BM25 with full dataset
            indexer = FAISSIndexer.load()
            existing_chunks = indexer._chunks
            build_bm25_corpus(existing_chunks)
            build_citation_edges(all_cases)
            return indexer
    else:
        new_cases = all_cases
        logger.info(f"Full rebuild: embedding all {len(new_cases)} cases")

    # ── Chunk new cases ───────────────────────────────────────────────────────
    new_chunks = []
    for doc in new_cases:
        new_chunks.extend(chunk_case(doc))
    logger.info(f"New chunks to embed: {len(new_chunks)}")

    # ── Embed and add to index ────────────────────────────────────────────────
    embedder = get_embedder()
    batch_size = 256

    if incremental and settings.faiss_index_file.exists():
        indexer = FAISSIndexer.load()
    else:
        indexer = FAISSIndexer(embedder.dim)

    for start in tqdm(range(0, len(new_chunks), batch_size), desc="Embedding"):
        batch = new_chunks[start: start + batch_size]
        vecs = embedder.embed([c.text for c in batch])
        indexer.add(batch, vecs)

    # ── Save merged index ─────────────────────────────────────────────────────
    indexer.save()
    logger.success(f"Index now has {indexer.index.ntotal} vectors total.")

    # ── Rebuild BM25 corpus and citation edges with ALL cases ─────────────────
    all_chunks = indexer._chunks
    build_bm25_corpus(all_chunks)
    build_citation_edges(all_cases)

    logger.success("Ingestion complete.")
    return indexer


if __name__ == "__main__":
    run_ingestion()
