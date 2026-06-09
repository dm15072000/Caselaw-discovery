"""Black's Law Dictionary ontology — legal term expansion."""

from __future__ import annotations

# A curated subset of Black's Law Dictionary term → synonyms/related terms.
# In production this could be loaded from a full database.
LEGAL_ONTOLOGY: dict[str, list[str]] = {
    # Constitutional
    "due process": ["procedural due process", "substantive due process", "fair hearing", "notice"],
    "equal protection": ["fourteenth amendment", "discrimination", "suspect classification"],
    "first amendment": ["free speech", "freedom of expression", "freedom of press", "freedom of religion"],
    "fourth amendment": ["search and seizure", "unreasonable search", "warrant requirement", "probable cause"],
    "fifth amendment": ["self-incrimination", "double jeopardy", "takings clause", "grand jury"],
    # Torts
    "negligence": ["duty of care", "breach of duty", "proximate cause", "damages", "tort"],
    "strict liability": ["products liability", "abnormally dangerous activity", "res ipsa loquitur"],
    "defamation": ["libel", "slander", "false statement", "publication", "reputational harm"],
    "battery": ["intentional tort", "harmful contact", "offensive contact"],
    "assault": ["apprehension", "threatening act", "imminent harm"],
    # Contract
    "contract": ["agreement", "offer", "acceptance", "consideration", "meeting of minds"],
    "breach": ["breach of contract", "anticipatory breach", "material breach", "damages"],
    "consideration": ["bargained-for exchange", "legal detriment", "quid pro quo"],
    "promissory estoppel": ["detrimental reliance", "equitable estoppel", "promise enforcement"],
    # Criminal
    "mens rea": ["criminal intent", "guilty mind", "scienter", "knowledge", "willfulness"],
    "actus reus": ["criminal act", "guilty act", "voluntary act"],
    "probable cause": ["reasonable suspicion", "articulable suspicion", "grounds for arrest"],
    "habeas corpus": ["unlawful detention", "writ of habeas corpus", "collateral review"],
    "miranda": ["miranda rights", "right to counsel", "custodial interrogation", "fifth amendment"],
    # Civil procedure
    "standing": ["injury in fact", "causation", "redressability", "justiciability"],
    "jurisdiction": ["subject matter jurisdiction", "personal jurisdiction", "in rem", "venue"],
    "res judicata": ["claim preclusion", "final judgment", "bar", "merger"],
    "collateral estoppel": ["issue preclusion", "actually litigated", "necessary to judgment"],
    "summary judgment": ["no genuine issue", "material fact", "judgment as matter of law"],
    # Property
    "adverse possession": ["hostile claim", "open and notorious", "continuous possession", "statute of limitations"],
    "easement": ["right of way", "easement appurtenant", "easement in gross", "servient estate"],
    "fee simple": ["fee simple absolute", "ownership", "freehold estate"],
    # Evidence
    "hearsay": ["out of court statement", "hearsay exception", "declarant", "truth of matter asserted"],
    "privilege": ["attorney-client privilege", "work product", "spousal privilege", "physician-patient"],
    "relevance": ["material evidence", "probative value", "prejudicial effect", "FRE 401"],
    # General
    "injunction": ["equitable relief", "temporary restraining order", "permanent injunction", "irreparable harm"],
    "damages": ["compensatory damages", "punitive damages", "nominal damages", "consequential damages"],
    "appeal": ["appellate review", "de novo review", "abuse of discretion", "clearly erroneous"],
    "statute of limitations": ["limitations period", "laches", "time bar", "accrual"],
    "class action": ["rule 23", "class certification", "representative action", "numerosity"],
}

# Build reverse index: term → canonical keys that include it
_REVERSE: dict[str, list[str]] = {}
for _key, _synonyms in LEGAL_ONTOLOGY.items():
    for _syn in _synonyms:
        _REVERSE.setdefault(_syn.lower(), []).append(_key)


def expand_legal_terms(query: str) -> list[str]:
    """
    Find legal terms in the query and return related ontology terms.
    Returns a deduplicated flat list of expansion terms.
    """
    q_lower = query.lower()
    found: set[str] = set()

    # Direct key match
    for key, synonyms in LEGAL_ONTOLOGY.items():
        if key in q_lower:
            found.update(synonyms)
            found.add(key)

    # Reverse synonym match
    for syn, keys in _REVERSE.items():
        if syn in q_lower:
            for k in keys:
                found.add(k)
                found.update(LEGAL_ONTOLOGY.get(k, []))

    # Remove terms already literally in query
    expansion = [t for t in sorted(found) if t.lower() not in q_lower]
    return expansion[:20]  # cap to avoid context explosion
