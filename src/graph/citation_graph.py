"""
Citation graph using NetworkX.

- Directed edges: source case → cited case
- BFS / DFS precedent chain traversal
- PageRank authority scoring
- Overruled case detection (heuristic keyword scan)
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Iterator

import networkx as nx
from loguru import logger

from src.config import settings
from src.models import CaseDocument, CaseNode, PrecedentChain


# Keywords that suggest a case has been overruled
_OVERRULED_KEYWORDS = {
    "overruled",
    "overruling",
    "expressly overruled",
    "we overrule",
    "is overruled",
    "hereby overruled",
    "reversed and overruled",
    "no longer good law",
    "disapproved",
    "abrogated",
}


def _is_overruled(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in _OVERRULED_KEYWORDS)


class CitationGraph:
    """NetworkX DiGraph where nodes are citation strings."""

    def __init__(self) -> None:
        self.g: nx.DiGraph = nx.DiGraph()
        self._pagerank: dict[str, float] = {}

    # ── Building ──────────────────────────────────────────────────────────────

    def add_case(self, doc: CaseDocument) -> None:
        citation = doc.primary_citation
        overruled = _is_overruled(doc.full_text)
        self.g.add_node(
            citation,
            case_name=doc.name,
            case_id=doc.id,
            decision_date=doc.decision_date,
            court=doc.court.name,
            pagerank_raw=doc.pagerank_score,
            is_overruled=overruled,
        )
        for ref in doc.cites_to:
            self.g.add_edge(citation, ref.cite)

    def build_from_cases(self, cases: list[CaseDocument]) -> None:
        for doc in cases:
            self.add_case(doc)
        self._compute_pagerank()
        logger.info(
            f"Citation graph: {self.g.number_of_nodes()} nodes, "
            f"{self.g.number_of_edges()} edges"
        )

    def build_from_edges_file(
        self,
        edges_path: Path | None = None,
        metadata_path: Path | None = None,
    ) -> None:
        """Reconstruct graph from saved JSONL files (faster than re-parsing)."""
        epath = edges_path or settings.citations_file
        mpath = metadata_path or settings.metadata_file

        # Load node metadata from chunk metadata JSONL
        if mpath.exists():
            seen: set[str] = set()
            with open(mpath, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    cit = rec["citation"]
                    if cit not in seen:
                        seen.add(cit)
                        self.g.add_node(
                            cit,
                            case_name=rec.get("case_name", ""),
                            case_id=rec.get("case_id", 0),
                            decision_date=rec.get("decision_date", ""),
                            court=rec.get("court", ""),
                            pagerank_raw=rec.get("pagerank_raw", 0.0),
                            is_overruled=rec.get("is_overruled", False),
                        )

        # Load edges
        if epath.exists():
            with open(epath, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    self.g.add_edge(rec["source"], rec["target"])

        self._compute_pagerank()
        logger.info(
            f"Citation graph loaded: {self.g.number_of_nodes()} nodes, "
            f"{self.g.number_of_edges()} edges"
        )

    def _compute_pagerank(self) -> None:
        if self.g.number_of_nodes() == 0:
            return
        self._pagerank = nx.pagerank(self.g, alpha=0.85, max_iter=200)
        # Write back to node attributes
        for node, score in self._pagerank.items():
            if node in self.g.nodes:
                self.g.nodes[node]["computed_pagerank"] = score

    # ── Queries ───────────────────────────────────────────────────────────────

    def get_pagerank(self, citation: str) -> float:
        return self._pagerank.get(citation, 0.0)

    def is_overruled(self, citation: str) -> bool:
        if citation not in self.g.nodes:
            return False
        return bool(self.g.nodes[citation].get("is_overruled", False))

    def _node_to_case_node(self, citation: str) -> CaseNode:
        attrs = self.g.nodes.get(citation, {})
        return CaseNode(
            citation=citation,
            case_name=attrs.get("case_name", citation),
            decision_date=attrs.get("decision_date", ""),
            court=attrs.get("court", ""),
            pagerank_score=self._pagerank.get(citation, 0.0),
            is_overruled=bool(attrs.get("is_overruled", False)),
        )

    def bfs_precedents(
        self,
        root: str,
        depth: int = 3,
        direction: str = "successors",
    ) -> PrecedentChain:
        """BFS from root node. direction='successors' follows outgoing citation edges."""
        visited: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(root, 0)])
        chain: list[CaseNode] = []

        while queue:
            node, d = queue.popleft()
            if node in visited or d > depth:
                continue
            visited.add(node)
            if node != root:
                chain.append(self._node_to_case_node(node))

            if d < depth:
                neighbors = (
                    self.g.successors(node)
                    if direction == "successors"
                    else self.g.predecessors(node)
                )
                for nbr in neighbors:
                    if nbr not in visited:
                        queue.append((nbr, d + 1))

        return PrecedentChain(
            root_citation=root,
            chain=chain,
            traversal_method="bfs",
            depth=depth,
        )

    def dfs_precedents(
        self,
        root: str,
        depth: int = 3,
        direction: str = "successors",
    ) -> PrecedentChain:
        """DFS from root node."""
        visited: set[str] = set()
        chain: list[CaseNode] = []

        def dfs(node: str, d: int) -> None:
            if node in visited or d > depth:
                return
            visited.add(node)
            if node != root:
                chain.append(self._node_to_case_node(node))
            neighbors = (
                self.g.successors(node)
                if direction == "successors"
                else self.g.predecessors(node)
            )
            for nbr in neighbors:
                dfs(nbr, d + 1)

        dfs(root, 0)
        return PrecedentChain(
            root_citation=root,
            chain=chain,
            traversal_method="dfs",
            depth=depth,
        )

    def citing_cases(self, citation: str) -> list[CaseNode]:
        """Cases that cite this one (in-neighbours)."""
        return [
            self._node_to_case_node(n)
            for n in self.g.predecessors(citation)
            if n in self.g.nodes
        ]

    def top_authorities(self, n: int = 10) -> list[CaseNode]:
        """Top-n cases by computed PageRank."""
        sorted_nodes = sorted(self._pagerank, key=self._pagerank.get, reverse=True)[:n]
        return [self._node_to_case_node(c) for c in sorted_nodes]


# Module-level singleton (lazy)
_graph: CitationGraph | None = None


def get_graph() -> CitationGraph:
    global _graph
    if _graph is None:
        _graph = CitationGraph()
        if settings.citations_file.exists() and settings.metadata_file.exists():
            _graph.build_from_edges_file()
        else:
            logger.warning("Citation graph files not found — graph will be empty until ingestion.")
    return _graph
