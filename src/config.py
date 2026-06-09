"""Central configuration loaded from .env / environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM Backend ────────────────────────────────────────────
    llm_backend: Literal["groq", "anthropic"] = "groq"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    # ── Embedding ──────────────────────────────────────────────
    embed_model: str = "law-ai/InLegalBERT"
    embed_batch_size: int = 32
    embed_device: str = "cpu"

    # ── Cross-Encoder Reranker ─────────────────────────────────
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_k: int = 20

    # ── Chunking ───────────────────────────────────────────────
    chunk_size: int = 400
    chunk_overlap: int = 80

    # ── Retrieval ──────────────────────────────────────────────
    faiss_top_k: int = 50
    bm25_top_k: int = 50
    rrf_k: int = 60
    final_top_k: int = 10

    # ── Paths ──────────────────────────────────────────────────
    data_dir: str = Field(default="data")
    index_dir: str = "index"
    output_dir: str = "output"

    # ── Feature flags ──────────────────────────────────────────
    enable_query_expansion: bool = True
    enable_reranker: bool = True
    enable_citation_graph: bool = True
    pagerank_weight: float = 0.3
    overruled_penalty: float = 0.5

    # ── Derived helpers ────────────────────────────────────────
    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def index_path(self) -> Path:
        p = Path(self.index_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def output_path(self) -> Path:
        p = Path(self.output_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def faiss_index_file(self) -> Path:
        return self.index_path / "faiss.index"

    @property
    def metadata_file(self) -> Path:
        return self.output_path / "metadata.jsonl"

    @property
    def citations_file(self) -> Path:
        return self.output_path / "citations.jsonl"

    @property
    def bm25_corpus_file(self) -> Path:
        return self.output_path / "bm25_corpus.jsonl"


# Singleton
settings = Settings()
