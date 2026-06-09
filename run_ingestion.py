"""
CLI entrypoint: run the full ingestion pipeline.

Usage:
    python run_ingestion.py
    python run_ingestion.py --data-dir "data/1 (1)/json"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).parent))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Legal RAG ingestion pipeline")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Path to directory containing court opinion JSON files",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Force full rebuild from scratch (default: incremental — skips already-indexed cases)",
    )
    args = parser.parse_args()

    from src.ingestion.pipeline import run_ingestion

    data_dir = Path(args.data_dir) if args.data_dir else None
    indexer = run_ingestion(data_dir, incremental=not args.full)
    logger.success(f"Done. FAISS index has {indexer.index.ntotal} vectors.")


if __name__ == "__main__":
    main()
