"""FastAPI endpoint contract tests (no real index required — uses mocks)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.models import (
    CaseNode,
    ChunkMetadata,
    ExpandedQuery,
    PrecedentChain,
    RAGResponse,
    RetrievedChunk,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="123_0",
        case_id=123,
        case_name="Test v. Case",
        citation="1 T.C. 1",
        decision_date="2001-01-01",
        court="Test Court",
        text="The defendant failed to exercise due care.",
        score=0.85,
        pagerank_score=1e-5,
        is_overruled=False,
        retrieval_method="hybrid_rrf",
    )


@pytest.fixture
def mock_rag_response(mock_chunk) -> RAGResponse:
    return RAGResponse(
        query="negligence duty of care",
        expanded_query=None,
        retrieved_chunks=[mock_chunk],
        answer="Based on [1 T.C. 1], negligence requires a duty of care. Confidence: Medium",
        citations_used=["1 T.C. 1"],
        confidence_score=0.6,
        overruled_warnings=[],
        processing_time_ms=120.5,
    )


@pytest.fixture
def client(mock_chunk, mock_rag_response):
    """TestClient with all heavy dependencies mocked."""
    from src.api.main import app, state

    # Mock state
    mock_indexer = MagicMock()
    mock_indexer.index.ntotal = 1000
    mock_indexer._chunks = [ChunkMetadata(
        chunk_id="123_0", case_id=123, case_name="Test v. Case",
        citation="1 T.C. 1", decision_date="2001-01-01", court="Test Court",
        jurisdiction="U.S.", chunk_index=0, text="The defendant failed to exercise due care.",
        pagerank_raw=1e-5, pagerank_percentile=0.5, is_overruled=False,
    )]

    mock_bm25 = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [mock_chunk]

    mock_graph = MagicMock()
    mock_graph.g.number_of_nodes.return_value = 500
    mock_graph.g.number_of_edges.return_value = 1200
    mock_graph.is_overruled.return_value = False
    mock_graph.get_pagerank.return_value = 1e-5
    mock_graph.g.nodes.__contains__ = lambda self, x: True

    state.indexer = mock_indexer
    state.bm25 = mock_bm25
    state.retriever = mock_retriever
    state.graph = mock_graph
    state.ready = True

    with patch("src.api.main.generate_answer", return_value=mock_rag_response):
        with patch("src.api.main.expand_query", return_value=ExpandedQuery(
            original="negligence duty of care",
            llm_rewritten="negligence duty of care breach damages",
            ontology_terms=["breach of duty", "damages"],
            boolean_query="negligence duty",
            all_terms=["negligence", "duty of care"],
        )):
            with patch("src.api.main.get_reranker") as mock_reranker_factory:
                mock_reranker = MagicMock()
                mock_reranker.rerank.return_value = [mock_chunk]
                mock_reranker_factory.return_value = mock_reranker
                yield TestClient(app)


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_health_ready(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ready"
    assert data["indexer_vectors"] == 1000
    assert data["graph_nodes"] == 500


def test_search_returns_rag_response(client):
    resp = client.post("/search", json={"query": "negligence duty of care"})
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert "retrieved_chunks" in data
    assert "confidence_score" in data
    assert isinstance(data["citations_used"], list)


def test_search_response_schema(client):
    resp = client.post("/search", json={"query": "negligence duty of care", "top_k": 5})
    assert resp.status_code == 200
    data = resp.json()
    # Validate all required RAGResponse fields present
    required_fields = {
        "query", "answer", "retrieved_chunks",
        "citations_used", "confidence_score",
        "overruled_warnings", "processing_time_ms",
    }
    assert required_fields.issubset(data.keys())


def test_search_query_too_short(client):
    resp = client.post("/search", json={"query": "ab"})
    assert resp.status_code == 422  # Pydantic validation error


def test_expand_endpoint(client):
    resp = client.post("/expand", json={"query": "due process liberty interest"})
    assert resp.status_code == 200
    data = resp.json()
    assert "original" in data
    assert "ontology_terms" in data or "llm_rewritten" in data


def test_graph_precedents_not_found(client):
    from src.api.main import state
    mock_graph = state.graph
    mock_graph.g.nodes.__contains__ = lambda self, x: False

    resp = client.get("/graph/precedents/NONEXISTENT%20CASE")
    assert resp.status_code == 404


def test_graph_precedents_found(client):
    from src.api.main import state
    mock_graph = state.graph
    mock_graph.g.nodes.__contains__ = lambda self, x: True
    mock_graph.bfs_precedents.return_value = PrecedentChain(
        root_citation="1 T.C. 1",
        chain=[
            CaseNode(
                citation="2 T.C. 1",
                case_name="Another v. Case",
                decision_date="1999-01-01",
                court="Test Court",
                pagerank_score=1e-5,
                is_overruled=False,
            )
        ],
        traversal_method="bfs",
        depth=3,
    )

    resp = client.get("/graph/precedents/1%20T.C.%201")
    assert resp.status_code == 200
    data = resp.json()
    assert data["root_citation"] == "1 T.C. 1"
    assert len(data["chain"]) == 1


def test_graph_case_found(client):
    from src.api.main import state
    mock_graph = state.graph
    mock_graph.g.nodes.__contains__ = lambda self, x: True
    mock_graph.g.nodes.__getitem__ = lambda self, x: {
        "case_name": "Test v. Case",
        "decision_date": "2001-01-01",
        "court": "Test Court",
    }
    mock_graph.g.in_degree.return_value = 3
    mock_graph.g.out_degree.return_value = 1
    mock_graph.citing_cases.return_value = []

    resp = client.get("/graph/case/1%20T.C.%201")
    assert resp.status_code == 200
    data = resp.json()
    assert data["citation"] == "1 T.C. 1"
    assert "pagerank_score" in data
    assert "citing_cases" in data


def test_search_top_k_respected(client):
    resp = client.post("/search", json={"query": "contract breach", "top_k": 3})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["retrieved_chunks"]) <= 3
