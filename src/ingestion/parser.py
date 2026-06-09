"""Parse raw court opinion JSON files into CaseDocument objects."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from loguru import logger

from src.models import CaseDocument


def parse_case_file(path: Path) -> CaseDocument | None:
    """Parse a single JSON file. Returns None on failure."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return CaseDocument.model_validate(raw)
    except Exception as exc:
        logger.warning(f"Failed to parse {path.name}: {exc}")
        return None


def iter_cases(data_dir: Path) -> Iterator[CaseDocument]:
    """
    Yield CaseDocument objects from all JSON files under data_dir.

    Handles two layouts:
      - data_dir/*.json          (single flat folder)
      - data_dir/*/json/*.json   (one sub-folder per volume, each with a json/ subfolder)
    """
    # Collect all JSON files: direct children first, then */json/*.json pattern
    files: list[Path] = sorted(data_dir.glob("*.json"))
    if not files:
        # Walk subdirectories: data/<vol>/json/*.json
        files = sorted(data_dir.glob("*/json/*.json"))

    logger.info(f"Found {len(files)} JSON files under {data_dir}")
    ok = 0
    for fp in files:
        doc = parse_case_file(fp)
        if doc is not None:
            ok += 1
            yield doc
    logger.info(f"Parsed {ok}/{len(files)} files successfully")
