"""
FastAPI application for the Legal Case Law Discovery & RAG system.

Endpoints:
  POST /search                           — Full RAG pipeline
  POST /expand                           — Query expansion only
  GET  /graph/precedents/{citation}      — BFS precedent chain
  GET  /graph/case/{citation}            — Case node info + citing cases
  GET  /health                           — Health check
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Query
from loguru import logger

from src.config import settings
from src.generation.answer_gen import generate_answer
from src.graph.citation_graph import CitationGraph, get_graph
from src.ingestion.indexer import FAISSIndexer
from src.models import (
    CaseNode,
    ExpandedQuery,
    PrecedentChain,
    QueryInput,
    RAGResponse,
    RetrievedChunk,
)
from src.query.expander import expand_query
from src.reranker.cross_encoder import get_reranker
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse import BM25Retriever


# ── App state ─────────────────────────────────────────────────────────────────

class AppState:
    indexer: FAISSIndexer | None = None
    bm25: BM25Retriever | None = None
    retriever: HybridRetriever | None = None
    graph: CitationGraph | None = None
    ready: bool = False


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all heavy models once on startup."""
    logger.info("Starting Legal RAG API — loading indexes...")
    try:
        state.indexer = FAISSIndexer.load()
        state.bm25 = BM25Retriever()
        state.bm25.build_from_corpus_file()
        state.retriever = HybridRetriever(state.indexer, state.bm25)
        state.graph = get_graph()
        if settings.enable_reranker:
            get_reranker()  # pre-warm
        state.ready = True
        logger.success("Legal RAG API ready.")
    except Exception as exc:
        logger.error(f"Startup failed: {exc}")
        state.ready = False
    yield
    logger.info("Legal RAG API shutting down.")


app = FastAPI(
    title="Legal Case Law Discovery & RAG API",
    version="1.0.0",
    description="Production-grade legal research with hybrid retrieval, citation graphs, and LLM generation.",
    lifespan=lifespan,
)


def _require_ready() -> None:
    if not state.ready:
        raise HTTPException(
            status_code=503,
            detail="Service not ready — run ingestion pipeline first.",
        )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready" if state.ready else "not_ready",
        "indexer_vectors": state.indexer.index.ntotal if state.indexer else 0,
        "graph_nodes": state.graph.g.number_of_nodes() if state.graph else 0,
        "graph_edges": state.graph.g.number_of_edges() if state.graph else 0,
        "llm_backend": settings.llm_backend,
        "embed_model": settings.embed_model,
    }


@app.post("/expand", response_model=ExpandedQuery)
def expand(body: QueryInput) -> ExpandedQuery:
    """Run query expansion (LLM rewrite + ontology + boolean parse) only."""
    return expand_query(body.query)


@app.post("/search", response_model=RAGResponse)
def search(body: QueryInput) -> RAGResponse:
    """Full RAG pipeline: expand → retrieve → rerank → generate."""
    _require_ready()
    t0 = time.perf_counter()

    # 1. Query expansion
    expanded: ExpandedQuery | None = None
    search_query = body.query
    if body.expand and settings.enable_query_expansion:
        try:
            expanded = expand_query(body.query)
            search_query = expanded.llm_rewritten or body.query
        except Exception as exc:
            logger.warning(f"Query expansion failed: {exc}")

    # 2. Hybrid retrieval (run against original + rewritten query)
    chunks: list[RetrievedChunk] = state.retriever.retrieve(
        search_query,
        top_k=settings.final_top_k * 2,  # wider net before reranking
    )
    if expanded and expanded.llm_rewritten and expanded.llm_rewritten != body.query:
        extra = state.retriever.retrieve(body.query, top_k=settings.final_top_k)
        # Merge deduplicated
        seen_ids = {c.chunk_id for c in chunks}
        for c in extra:
            if c.chunk_id not in seen_ids:
                chunks.append(c)
                seen_ids.add(c.chunk_id)

    # 3. Citation graph authority scoring (boost PageRank)
    if body.use_graph and settings.enable_citation_graph and state.graph:
        for chunk in chunks:
            computed_pr = state.graph.get_pagerank(chunk.citation)
            if computed_pr > 0:
                chunk = chunk.model_copy(update={"pagerank_score": computed_pr})

        # Flag overruled cases
        chunks = [
            c.model_copy(update={"is_overruled": state.graph.is_overruled(c.citation)})
            for c in chunks
        ]

    # 4. Reranking
    if settings.enable_reranker:
        try:
            chunks = get_reranker().rerank(body.query, chunks, top_k=settings.reranker_top_k)
        except Exception as exc:
            logger.warning(f"Reranker failed: {exc}")

    # 5. Trim to final top-k
    chunks = chunks[: body.top_k]

    # 6. Answer generation
    elapsed_ms = (time.perf_counter() - t0) * 1000
    response = generate_answer(body.query, chunks, expanded, elapsed_ms)

    logger.info(
        f"Search '{body.query[:60]}' → {len(chunks)} chunks, "
        f"confidence={response.confidence_score:.2f}, {elapsed_ms:.0f}ms"
    )
    return response


@app.get("/graph/precedents/{citation}", response_model=PrecedentChain)
def get_precedents(
    citation: str,
    depth: int = Query(default=3, ge=1, le=6),
    method: str = Query(default="bfs", pattern="^(bfs|dfs)$"),
    direction: str = Query(default="successors", pattern="^(successors|predecessors)$"),
) -> PrecedentChain:
    """Traverse the citation graph from a given case citation."""
    _require_ready()
    citation = unquote(citation)
    graph = state.graph
    if graph is None:
        raise HTTPException(status_code=503, detail="Citation graph not loaded.")

    if citation not in graph.g.nodes:
        raise HTTPException(
            status_code=404,
            detail=f"Citation '{citation}' not found in graph. "
                   f"Graph has {graph.g.number_of_nodes()} nodes.",
        )

    if method == "bfs":
        return graph.bfs_precedents(citation, depth=depth, direction=direction)
    return graph.dfs_precedents(citation, depth=depth, direction=direction)


@app.get("/graph/case/{citation}")
def get_case_info(citation: str) -> dict[str, Any]:
    """Get citation node info, citing cases, and computed PageRank."""
    _require_ready()
    citation = unquote(citation)
    graph = state.graph
    if graph is None:
        raise HTTPException(status_code=503, detail="Citation graph not loaded.")

    if citation not in graph.g.nodes:
        raise HTTPException(status_code=404, detail=f"Citation '{citation}' not found.")

    attrs = graph.g.nodes[citation]
    citing = graph.citing_cases(citation)

    return {
        "citation": citation,
        "case_name": attrs.get("case_name", ""),
        "decision_date": attrs.get("decision_date", ""),
        "court": attrs.get("court", ""),
        "pagerank_score": graph.get_pagerank(citation),
        "is_overruled": graph.is_overruled(citation),
        "in_degree": graph.g.in_degree(citation),
        "out_degree": graph.g.out_degree(citation),
        "citing_cases": [c.model_dump() for c in citing[:20]],
    }
