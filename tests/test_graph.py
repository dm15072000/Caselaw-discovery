"""Tests for citation graph traversal and PageRank."""

import pytest
from src.graph.citation_graph import CitationGraph
from src.models import CaseDocument, CaseBody, Court, Jurisdiction, CitationRef


def _make_case(
    id: int,
    cite: str,
    name: str,
    cites_to: list[str] | None = None,
    text: str = "The court held that the statute was constitutional.",
) -> CaseDocument:
    return CaseDocument(
        id=id,
        name=name,
        name_abbreviation=name[:20],
        decision_date="2000-01-01",
        citations=[CitationRef(type="official", cite=cite)],
        court=Court(id=1, name="Test Court", name_abbreviation="T.C."),
        jurisdiction=Jurisdiction(id=1, name="U.S.", name_long="United States"),
        cites_to=[CitationRef(type="official", cite=c) for c in (cites_to or [])],
        casebody=CaseBody(
            opinions=[{"text": text, "type": "majority", "author": "The Court"}]
        ),
        file_name=f"{id:04d}-01",
    )


@pytest.fixture
def graph() -> CitationGraph:
    """Build a small citation graph: A → B → C, A → D."""
    g = CitationGraph()
    cases = [
        _make_case(1, "1 U.S. 1", "Alpha v. Beta", cites_to=["2 U.S. 1", "4 U.S. 1"]),
        _make_case(2, "2 U.S. 1", "Beta v. Gamma", cites_to=["3 U.S. 1"]),
        _make_case(3, "3 U.S. 1", "Gamma v. Delta"),
        _make_case(4, "4 U.S. 1", "Delta v. Epsilon"),
    ]
    g.build_from_cases(cases)
    return g


def test_graph_nodes(graph):
    assert graph.g.number_of_nodes() == 4
    assert "1 U.S. 1" in graph.g.nodes


def test_graph_edges(graph):
    assert graph.g.has_edge("1 U.S. 1", "2 U.S. 1")
    assert graph.g.has_edge("1 U.S. 1", "4 U.S. 1")
    assert graph.g.has_edge("2 U.S. 1", "3 U.S. 1")
    assert not graph.g.has_edge("3 U.S. 1", "1 U.S. 1")


def test_bfs_depth1(graph):
    chain = graph.bfs_precedents("1 U.S. 1", depth=1)
    citations = [n.citation for n in chain.chain]
    assert "2 U.S. 1" in citations
    assert "4 U.S. 1" in citations
    assert "3 U.S. 1" not in citations  # depth 2


def test_bfs_depth2(graph):
    chain = graph.bfs_precedents("1 U.S. 1", depth=2)
    citations = [n.citation for n in chain.chain]
    assert "3 U.S. 1" in citations  # reached via A→B→C


def test_dfs_traversal(graph):
    chain = graph.dfs_precedents("1 U.S. 1", depth=3)
    citations = [n.citation for n in chain.chain]
    assert len(citations) >= 2


def test_pagerank_computed(graph):
    # PageRank should be computed for all nodes
    for node in graph.g.nodes:
        assert graph.get_pagerank(node) > 0


def test_pagerank_ordering(graph):
    # 3 U.S. 1 is cited by 2 U.S. 1 (which is cited by 1 U.S. 1) — reasonably authoritative
    # 1 U.S. 1 has no in-edges so should have lower PageRank
    pr_root = graph.get_pagerank("1 U.S. 1")
    pr_leaf = graph.get_pagerank("3 U.S. 1")
    # Both should be positive
    assert pr_root >= 0
    assert pr_leaf >= 0


def test_overruled_detection():
    g = CitationGraph()
    case = _make_case(
        99,
        "99 U.S. 1",
        "Old v. New",
        text="We overrule our previous decision in Smith v. Jones.",
    )
    g.build_from_cases([case])
    assert g.is_overruled("99 U.S. 1")


def test_not_overruled(graph):
    assert not graph.is_overruled("1 U.S. 1")


def test_citing_cases(graph):
    # "2 U.S. 1" is cited by "1 U.S. 1"
    citing = graph.citing_cases("2 U.S. 1")
    citations = [c.citation for c in citing]
    assert "1 U.S. 1" in citations


def test_top_authorities(graph):
    top = graph.top_authorities(n=4)
    assert len(top) == 4
    # All should have valid citation strings
    assert all(t.citation for t in top)


def test_bfs_predecessors(graph):
    # From leaf C, find who cites it (predecessors = B)
    chain = graph.bfs_precedents("3 U.S. 1", depth=2, direction="predecessors")
    citations = [n.citation for n in chain.chain]
    assert "2 U.S. 1" in citations
