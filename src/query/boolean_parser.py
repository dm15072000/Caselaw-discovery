"""
Westlaw-style boolean query parser.

Supported operators:
  AND          — both terms must appear
  OR           — either term must appear
  NOT          — exclude term
  /p           — terms in same paragraph (treated as AND)
  /s           — terms in same sentence (treated as AND)
  /n  (e.g. /5) — terms within n word-positions of each other
  "phrase"     — exact phrase

Returns a ParsedQuery with required, optional, excluded, phrases, and proximity
lists.  Proximity uses the convention: abs(pos_a - pos_b) <= n.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ParsedQuery:
    required: list[str] = field(default_factory=list)   # AND
    optional: list[str] = field(default_factory=list)   # OR
    excluded: list[str] = field(default_factory=list)   # NOT
    phrases: list[str] = field(default_factory=list)    # "phrase"
    proximity: list[tuple[str, str, int]] = field(default_factory=list)  # (t1, t2, n)

    def to_query_string(self) -> str:
        """Flat string for BM25 / embedding (all signal terms joined)."""
        parts: list[str] = []
        parts.extend(self.required)
        parts.extend(self.optional)
        parts.extend(self.phrases)
        return " ".join(parts)

    def matches(self, text: str) -> bool:
        """Evaluate this parsed query against a plain-text string."""
        t = text.lower()

        # Required terms
        for term in self.required:
            if term.lower() not in t:
                return False

        # Excluded terms
        for term in self.excluded:
            if term.lower() in t:
                return False

        # Phrases
        for phrase in self.phrases:
            if phrase.lower() not in t:
                return False

        # Proximity: abs(pos_a - pos_b) <= n
        words = t.split()
        for t1, t2, n in self.proximity:
            positions1 = [i for i, w in enumerate(words) if t1.lower() in w]
            positions2 = [i for i, w in enumerate(words) if t2.lower() in w]
            found = any(
                abs(p1 - p2) <= n
                for p1 in positions1
                for p2 in positions2
            )
            if not found:
                return False

        return True


def parse_boolean_query(raw: str) -> ParsedQuery:
    """Parse a Westlaw-style boolean query string into a ParsedQuery."""
    pq = ParsedQuery()

    # ── Step 1: Extract quoted phrases ───────────────────────────────────────
    phrases: list[str] = re.findall(r'"([^"]+)"', raw)
    pq.phrases = phrases
    raw = re.sub(r'"[^"]+"', " ", raw)

    # ── Step 2: Normalise /p and /s to AND ───────────────────────────────────
    raw = re.sub(r'\s*/p\b', ' AND ', raw, flags=re.IGNORECASE)
    raw = re.sub(r'\s*/s\b', ' AND ', raw, flags=re.IGNORECASE)

    # ── Step 3: Capture /n proximity pairs, then replace with AND ────────────
    def _record_prox(m: re.Match) -> str:
        t1 = m.group(1).strip("()")
        n = int(m.group(2))
        t2 = m.group(3).strip("()")
        if t1.upper() not in ("AND", "OR", "NOT") and t2.upper() not in ("AND", "OR", "NOT"):
            pq.proximity.append((t1.lower(), t2.lower(), n))
        return f"{t1} AND {t2}"

    raw = re.sub(r'(\w+)\s*/(\d+)\s*(\w+)', _record_prox, raw, flags=re.IGNORECASE)

    # ── Step 4: Token-level AND / OR / NOT parsing ───────────────────────────
    tokens = raw.split()
    mode = "or"       # default: OR
    negate_next = False
    last_term: str | None = None

    for tok in tokens:
        clean = tok.strip("()")
        upper = clean.upper()

        if upper == "AND":
            mode = "and"
            # Retroactively promote the previous OR term to required
            if last_term is not None and last_term in pq.optional:
                pq.optional.remove(last_term)
                if last_term not in pq.required:
                    pq.required.append(last_term)
            continue

        if upper == "OR":
            mode = "or"
            continue

        if upper == "NOT":
            negate_next = True
            continue

        if not clean:
            continue

        term = clean.lower()

        if negate_next:
            pq.excluded.append(term)
            negate_next = False
            last_term = None
        elif mode == "and":
            if term not in pq.required:
                pq.required.append(term)
            last_term = term
        else:
            pq.optional.append(term)
            last_term = term

    # ── Step 5: Ensure proximity terms are in required (not just optional) ───
    for t1, t2, _ in pq.proximity:
        for t in (t1, t2):
            if t not in pq.excluded and t not in pq.required:
                if t in pq.optional:
                    pq.optional.remove(t)
                pq.required.append(t)

    return pq
