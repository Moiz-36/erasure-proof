"""Find: every trace of one person across the given stores.

Confidence rule (DECISIONS.md 009):
  high    the chunk is tagged with the person's customer ID, or the chunk contains at least one
          STRONG identifier (email, phone, IBAN, customer ID). Every hit in that chunk is high,
          because the strong identifier tells us which of two same-named people it is.
  review  the chunk only contains WEAK identifiers (name forms). It might be a namesake, so a
          human decides. Erase never acts on review hits.

Derived records (DECISIONS.md 013): a record built from other chunks, like a semantic cache
answer, lists them in `metadata["derived_from"]`. After every store has been scanned, such a
record gets a "derived" hit when one of its sources was hit, with the best confidence of those
sources. This finds cached answers that never name the person. One level only: a record
derived from another derived record is not followed.

Lossless stores (DECISIONS.md 013.1): a store with `lossless_delete = True` (the semantic cache)
only holds copies that can be rebuilt from other stores. Dropping one of its records by mistake
costs a cache miss, not anyone's data, so a human review adds nothing and every hit there is
high. In the report these count as "invalidated", not "erased".

Spreading by document (DECISIONS.md 019): "nearby" in rule 009 means "in the same document",
not only the same chunk. Once a long document is split, the header chunk with the email and the
complaint chunk with only "Mr. Hernandez" are two chunks of one doc_id. When any chunk of a
document has a high hit, the review hits in its sibling chunks (in any store, same doc_id) are
raised to high and marked `spread=True`. A chunk with no identifier at all (only "he") has no
hit to raise; that is measured, not hidden (`python -m benchmark long-docs`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace

from erasure_proof.find.content import Match, find_in_text
from erasure_proof.find.hits import Confidence, Hit
from erasure_proof.find.metadata import owned_by
from erasure_proof.profile import Profile
from erasure_proof.records import DERIVED_FROM, Chunk
from erasure_proof.stores.base import Store

__all__ = ["Hit", "find", "hits_for", "spread_by_document"]


def find(
    profile: Profile,
    stores: Iterable[Store],
    *,
    provenance: bool = True,
    spread: bool = True,
) -> list[Hit]:
    stores = list(stores)  # iterated twice below
    hits: list[Hit] = []
    derived: list[tuple[str, Chunk]] = []  # (location, chunk) for records with sources
    lossless = {s.location for s in stores if getattr(s, "lossless_delete", False)}

    for store in stores:
        for chunk in store.iter_chunks():
            if provenance and chunk.metadata.get(DERIVED_FROM):
                derived.append((store.location, chunk))
            hits += _direct_hits(store.location, chunk, profile)

    if spread:
        hits = spread_by_document(hits)
    confidence_of: dict[str, Confidence] = {}  # chunk_id -> best confidence of its direct hits
    for h in hits:
        if confidence_of.get(h.chunk_id) != "high":
            confidence_of[h.chunk_id] = h.confidence

    for location, chunk in derived:
        found = [confidence_of[s] for s in chunk.metadata[DERIVED_FROM] if s in confidence_of]
        if found:
            hits.append(
                Hit(
                    location,
                    chunk.chunk_id,
                    chunk.doc_id,
                    "derived",
                    "provenance",
                    "derived_from",
                    None,
                    "",
                    "high" if "high" in found else "review",
                )
            )
    return [replace(h, confidence="high") if h.location in lossless else h for h in hits]


def spread_by_document(hits: Sequence[Hit]) -> list[Hit]:
    """Raise review hits to high when another chunk of the same document has a high hit (019).

    The strong identifier in the header tells us which of two namesakes the document is about,
    the same way it does inside one chunk (009). Derived hits are never used as anchors: a cache
    entry's doc_id is its own, and provenance already carries confidence across.
    """
    anchored = {h.doc_id for h in hits if h.confidence == "high" and h.source != "derived"}
    return [
        replace(h, confidence="high", spread=True)
        if h.confidence == "review" and h.doc_id in anchored
        else h
        for h in hits
    ]


def _direct_hits(location: str, chunk: Chunk, profile: Profile) -> list[Hit]:
    """Metadata and content hits for one chunk. All share one confidence (rule 009)."""
    return hits_for(location, chunk, owned_by(chunk, profile), find_in_text(chunk.text, profile))


def hits_for(location: str, chunk: Chunk, owner: str | None, matches: Sequence[Match]) -> list[Hit]:
    """Turn an owner-tag match and content matches into hits, applying rule 009.

    Shared with the ingestion gate (suppress.py), which finds matches its own way but must
    decide confidence exactly as Find does.
    """
    if owner is None and not matches:
        return []

    strong = owner is not None or any(m.variant.strength == "strong" for m in matches)
    confidence: Confidence = "high" if strong else "review"

    out: list[Hit] = []
    if owner is not None:
        out.append(
            Hit(
                location,
                chunk.chunk_id,
                chunk.doc_id,
                "metadata",
                "customer_id",
                "owner_tag",
                None,
                owner,
                "high",
            )
        )
    for m in matches:
        out.append(
            Hit(
                location,
                chunk.chunk_id,
                chunk.doc_id,
                "content",
                m.variant.kind,
                m.variant.rule,
                (m.start, m.end),
                m.text,
                confidence,
            )
        )
    return out
