"""Pydantic v2 domain models for the Legal RAG system."""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


# ── Ingestion Models ──────────────────────────────────────────────────────────

class CitationRef(BaseModel):
    """Used for the top-level 'citations' list (type + cite)."""
    type: str
    cite: str


class CaseCiteTo(BaseModel):
    """Used for 'cites_to' list — different schema from CitationRef."""
    cite: str
    category: Optional[str] = None
    reporter: Optional[str] = None
    case_ids: list[int] = []
    opinion_index: Optional[int] = None
    case_paths: list[str] = []


class Court(BaseModel):
    id: int
    name: str
    name_abbreviation: str


class Jurisdiction(BaseModel):
    id: int
    name: str
    name_long: str


class PageRankInfo(BaseModel):
    raw: float
    percentile: float


class Analysis(BaseModel):
    cardinality: Optional[int] = None
    char_count: Optional[int] = None
    ocr_confidence: Optional[float] = None
    pagerank: Optional[PageRankInfo] = None
    word_count: Optional[int] = None


class Opinion(BaseModel):
    text: str
    type: str
    author: Optional[str] = None


class CaseBody(BaseModel):
    judges: list[str] = []
    parties: list[str] = []
    opinions: list[Opinion] = []
    attorneys: list[str] = []
    corrections: str = ""
    head_matter: str = ""


class CaseDocument(BaseModel):
    """Full parsed representation of a court opinion JSON file."""

    id: int
    name: str
    name_abbreviation: str
    decision_date: str
    docket_number: str = ""
    first_page: str = ""
    last_page: str = ""
    citations: list[CitationRef] = []
    court: Court
    jurisdiction: Jurisdiction
    cites_to: list[CaseCiteTo] = []
    analysis: Optional[Analysis] = None
    casebody: CaseBody
    file_name: str

    @property
    def primary_citation(self) -> str:
        """Return the most official citation string."""
        official = [c for c in self.citations if c.type == "official"]
        if official:
            return official[0].cite
        return self.citations[0].cite if self.citations else self.name_abbreviation

    @property
    def full_text(self) -> str:
        """Concatenate head matter + all opinion texts."""
        parts: list[str] = []
        if self.casebody.head_matter:
            parts.append(self.casebody.head_matter)
        for op in self.casebody.opinions:
            parts.append(op.text)
        return "\n\n".join(parts)

    @property
    def pagerank_score(self) -> float:
        if self.analysis and self.analysis.pagerank:
            return self.analysis.pagerank.raw
        return 0.0


# ── Chunk Models ──────────────────────────────────────────────────────────────

class ChunkMetadata(BaseModel):
    """Metadata stored per vector chunk in the FAISS/BM25 index."""

    chunk_id: str                      # "{case_id}_{chunk_index}"
    case_id: int
    case_name: str
    citation: str
    decision_date: str
    court: str
    jurisdiction: str
    chunk_index: int
    text: str
    pagerank_raw: float = 0.0
    pagerank_percentile: float = 0.0
    is_overruled: bool = False


# ── API Request / Response Models ─────────────────────────────────────────────

class QueryInput(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50)
    expand: bool = True
    use_graph: bool = True
    filters: dict[str, Any] = {}


class ExpandedQuery(BaseModel):
    original: str
    llm_rewritten: Optional[str] = None
    ontology_terms: list[str] = []
    boolean_query: Optional[str] = None
    all_terms: list[str] = []


class RetrievedChunk(BaseModel):
    chunk_id: str
    case_id: int
    case_name: str
    citation: str
    decision_date: str
    court: str
    text: str
    score: float
    pagerank_score: float = 0.0
    is_overruled: bool = False
    retrieval_method: str = "hybrid"


class RAGResponse(BaseModel):
    query: str
    expanded_query: Optional[ExpandedQuery] = None
    retrieved_chunks: list[RetrievedChunk] = []
    answer: str
    citations_used: list[str] = []
    confidence_score: float = 0.0
    overruled_warnings: list[str] = []
    processing_time_ms: float = 0.0


# ── Graph Models ──────────────────────────────────────────────────────────────

class CaseNode(BaseModel):
    citation: str
    case_name: str
    decision_date: str
    court: str
    pagerank_score: float = 0.0
    is_overruled: bool = False


class PrecedentChain(BaseModel):
    root_citation: str
    chain: list[CaseNode] = []
    traversal_method: str = "bfs"
    depth: int = 3
