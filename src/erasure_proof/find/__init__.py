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

"Nearby" currently means "in the same chunk". Chunks are short (DECISIONS.md 004); once long
documents are split, this becomes a character window.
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

__all__ = ["Hit", "find", "hits_for"]


def find(profile: Profile, stores: Iterable[Store], *, provenance: bool = True) -> list[Hit]:
    stores = list(stores)  # iterated twice below
    hits: list[Hit] = []
    confidence_of: dict[str, Confidence] = {}  # chunk_id -> confidence of its direct hits
    derived: list[tuple[str, Chunk]] = []  # (location, chunk) for records with sources
    lossless = {s.location for s in stores if getattr(s, "lossless_delete", False)}

    for store in stores:
        for chunk in store.iter_chunks():
            if provenance and chunk.metadata.get(DERIVED_FROM):
                derived.append((store.location, chunk))
            direct = _direct_hits(store.location, chunk, profile)
            if direct:
                hits += direct
                confidence_of[chunk.chunk_id] = direct[0].confidence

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
