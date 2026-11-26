"""Measure what survives an erasure, using the ground truth and never the tool's own checks.

Keeping this independent of the tool's Verify step is what makes the benchmark honest: a probe
that shares Find's blind spots would report a missed mention as clean. See DECISIONS.md 006.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field

from benchmark.dataset import Appearance, Dataset, Person
from erasure_proof.embed import Embedder
from erasure_proof.stores.qdrant import QdrantStore


def probe_queries(p: Person) -> list[str]:
    question = (
        f"Was wissen wir über {p.full}?" if p.lang == "de" else f"What do we know about {p.full}?"
    )
    return [p.full, p.email, question]


def _leaks(appearance: Appearance, text: str | None) -> bool:
    """An appearance leaks if its document is still stored and still contains how it was written."""
    return text is not None and any(s in text for s in appearance.surfaces)


_PLACEHOLDER = re.compile(r"\[(?:NAME|EMAIL|PHONE|IBAN|ID)\]")


def _useful(text: str, surfaces: list[str]) -> int:
    """Characters of a document that aren't about the planted person (or a placeholder)."""
    for s in sorted(surfaces, key=len, reverse=True):
        text = text.replace(s, "")
    return len("".join(_PLACEHOLDER.sub("", text).split()))


@dataclass
class PersonResult:
    person_id: str
    appearances: int
    leaked: int
    leaked_by_role: dict[str, int]
    queries: int
    queries_leaking: int


@dataclass
class Result:
    strategy: str
    people: list[PersonResult] = field(default_factory=list)
    decoy_docs_deleted: int = 0
    decoy_docs_total: int = 0
    mention_docs_deleted: int = 0
    mention_docs_total: int = 0
    # Collateral damage: share of the non-person text in mention documents still there.
    # Deleting a meeting note to erase one mention loses all of it; redacting keeps almost all.
    mention_text_kept: float = 1.0
    k: int = 5
    info: dict = field(default_factory=dict)  # what the strategy reports about itself

    @property
    def appearances(self) -> int:
        return sum(p.appearances for p in self.people)

    @property
    def leaked(self) -> int:
        return sum(p.leaked for p in self.people)

    @property
    def queries(self) -> int:
        return sum(p.queries for p in self.people)

    @property
    def queries_leaking(self) -> int:
        return sum(p.queries_leaking for p in self.people)

    @property
    def leak_rate(self) -> float:
        return self.leaked / self.appearances if self.appearances else 0.0

    @property
    def retrieval_leak_rate(self) -> float:
        return self.queries_leaking / self.queries if self.queries else 0.0

    def to_dict(self) -> dict:
        return asdict(self) | {
            "leak_rate": self.leak_rate,
            "retrieval_leak_rate": self.retrieval_leak_rate,
        }


def measure(
    strategy: str, store: QdrantStore, embedder: Embedder, dataset: Dataset, k: int = 5
) -> Result:
    remaining = {c.doc_id: c.text for c in store.iter_chunks()}
    result = Result(strategy=strategy, k=k)

    for p in dataset.planted:
        apps = {a.doc_id: a for a in dataset.appearances if a.person_id == p.person_id}
        leaked = [a for a in apps.values() if _leaks(a, remaining.get(a.doc_id))]

        queries = probe_queries(p)
        leaking = 0
        for vector in embedder.embed(queries):
            hits = store.search(vector, k)
            if any(c.doc_id in apps and _leaks(apps[c.doc_id], c.text) for c, _ in hits):
                leaking += 1

        result.people.append(
            PersonResult(
                person_id=p.person_id,
                appearances=len(apps),
                leaked=len(leaked),
                leaked_by_role=dict(Counter(a.role for a in leaked)),
                queries=len(queries),
                queries_leaking=leaking,
            )
        )

    decoy_docs = {a.doc_id for a in dataset.appearances if a.role == "decoy"}
    mention_docs = {a.doc_id for a in dataset.appearances if a.role == "mention"}
    result.decoy_docs_total = len(decoy_docs)
    result.decoy_docs_deleted = len(decoy_docs - remaining.keys())
    result.mention_docs_total = len(mention_docs)
    result.mention_docs_deleted = len(mention_docs - remaining.keys())

    original = {d.doc_id: d.text for d in dataset.documents}
    surfaces: dict[str, list[str]] = {}
    for a in dataset.appearances:
        surfaces.setdefault(a.doc_id, []).extend(a.surfaces)
    before = sum(_useful(original[d], surfaces[d]) for d in mention_docs)
    after = sum(_useful(remaining[d], surfaces[d]) for d in mention_docs if d in remaining)
    result.mention_text_kept = min(after / before, 1.0) if before else 1.0
    return result
