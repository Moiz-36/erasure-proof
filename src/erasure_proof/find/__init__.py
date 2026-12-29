"""Find: every trace of one person across the given stores.

Confidence rule (DECISIONS.md 009):
  high    the chunk is tagged with the person's customer ID, or the chunk contains at least one
          STRONG identifier (email, phone, IBAN, customer ID). Every hit in that chunk is high,
          because the strong identifier tells us which of two same-named people it is.
  review  the chunk only contains WEAK identifiers (name forms). It might be a namesake, so a
          human decides. Erase never acts on review hits.
An email with "_" before it is weak too. The person's phone, IBAN or customer ID in the same chunk
says it is theirs. Their usual email doesn't (two addresses side by side are often two people), and
nor does another chunk of the document.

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

Two guards on spreading:
- Anchors are remembered across rounds. Once the header's email is redacted, the document has
  no high hit left, so a sibling that wasn't erased in round 1 would fall back to review. The
  pipeline passes the doc_ids anchored so far as `anchors`, to Find and to Verify.
- Salutations that don't fit stay in review. With the profile's gender (008, optional), a
  salutation of the other gender ("Mrs. Hernandez" in Fred's ticket) is never raised: likely a
  relative, so a human decides. Without it, a document that uses both "Mr." and "Mrs.
  Hernandez" keeps all its salutation-only hits in review, and a lone "Mrs." is still raised.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import replace

from erasure_proof.find.content import Match, find_in_record, find_in_text
from erasure_proof.find.hits import Confidence, Hit
from erasure_proof.find.metadata import owned_by
from erasure_proof.profile import SIMILAR, Profile
from erasure_proof.records import DERIVED_FROM, Chunk
from erasure_proof.stores.base import Store, cited_id

__all__ = ["Hit", "anchored_docs", "find", "hits_for", "spread_by_document"]


def find(
    profile: Profile,
    stores: Iterable[Store],
    *,
    provenance: bool = True,
    spread: bool = True,
    anchors: Collection[str] = (),
) -> list[Hit]:
    """Every trace of the person. `anchors`: doc_ids known to be theirs from an earlier round."""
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
        hits = spread_by_document(hits, anchors, profile.gender)
    # Confidence of each hit record, by (location, chunk_id): two stores may reuse a chunk_id.
    confidence_of: dict[tuple[str, str], Confidence] = {}
    for h in hits:
        if confidence_of.get((h.location, h.chunk_id)) != "high":
            confidence_of[(h.location, h.chunk_id)] = h.confidence
    by_id: dict[str, list[tuple[str, Confidence]]] = {}
    store_at = {s.location: s for s in stores}
    for (loc, cid), conf in confidence_of.items():
        by_id.setdefault(cited_id(store_at[loc], cid), []).append((loc, conf))
    source_of = {s.location: getattr(s, "derived_location", None) for s in stores}

    for location, chunk in derived:
        # A store that says where its sources live is resolved against that store only;
        # otherwise against any store with that chunk_id.
        src = source_of.get(location)
        found = [
            conf
            for cid in chunk.metadata[DERIVED_FROM]
            for loc, conf in by_id.get(cid, [])
            if src is None or loc == src
        ]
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


def anchored_docs(hits: Iterable[Hit]) -> set[str]:
    """doc_ids with a high hit of their own: a strong identifier or owner tag, not spread.

    Derived hits are never anchors: a cache entry's doc_id is its own, and provenance already
    carries confidence across.
    """
    return {
        h.doc_id for h in hits if h.confidence == "high" and h.source != "derived" and not h.spread
    }


_SALUTATION_GENDER = {"mr": "m", "herr": "m", "ms": "f", "mrs": "f", "frau": "f"}


def _salutation(h: Hit) -> str | None:
    """'m' or 'f' when the hit is a salutation form ("Mrs. Hernandez"), else None."""
    if h.kind != "name" or not h.matched_text:
        return None
    return _SALUTATION_GENDER.get(h.matched_text.split()[0].rstrip(".").lower())


def spread_by_document(
    hits: Sequence[Hit], anchors: Collection[str] = (), gender: str | None = None
) -> list[Hit]:
    """Raise review hits to high when another chunk of the same document has a high hit (019).

    The strong identifier in the header tells us which of two namesakes the document is about,
    the same way it does inside one chunk (009). `anchors` adds doc_ids anchored in an earlier
    round. `gender` ("f"/"m"): salutations of the other gender stay in review. Without it,
    salutation hits in a document that uses both genders' salutations stay in review.
    """
    anchored = anchored_docs(hits) | set(anchors)
    genders: dict[str, set[str]] = {}
    for h in hits:
        g = _salutation(h)
        if g and h.doc_id in anchored:
            genders.setdefault(h.doc_id, set()).add(g)
    mixed = {d for d, gs in genders.items() if len(gs) > 1}

    def raise_it(h: Hit) -> bool:
        if h.confidence != "review" or h.doc_id not in anchored or h.rule == SIMILAR:
            return False
        g = _salutation(h)
        if g is None:
            return True
        if gender is not None:
            return g == gender
        return h.doc_id not in mixed

    return [replace(h, confidence="high", spread=True) if raise_it(h) else h for h in hits]


def _direct_hits(location: str, chunk: Chunk, profile: Profile) -> list[Hit]:
    """Metadata and content hits for one chunk. All share one confidence (rule 009)."""
    matches = find_in_record(chunk, lambda text: find_in_text(text, profile))
    return hits_for(location, chunk, owned_by(chunk, profile), matches)


def hits_for(location: str, chunk: Chunk, owner: str | None, matches: Sequence[Match]) -> list[Hit]:
    """Turn an owner-tag match and content matches into hits, applying rule 009.

    Shared with the ingestion gate (suppress.py), which finds matches its own way but must
    decide confidence exactly as Find does.
    """
    if owner is None and not matches:
        return []

    strong = owner is not None or any(m.variant.strength == "strong" for m in matches)
    confidence: Confidence = "high" if strong else "review"
    known = owner is not None or any(
        m.variant.strength == "strong" and m.variant.kind != "email" for m in matches
    )
    similar: Confidence = "high" if known else "review"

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
                "payload" if m.field else "content",
                m.variant.kind,
                m.variant.rule,
                (m.start, m.end),
                m.text,
                similar if m.variant.rule == SIMILAR else confidence,
                field=m.field,
            )
        )
    return out
