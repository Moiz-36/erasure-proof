"""Find: every trace of one person across the given stores.

Confidence rule (DECISIONS.md 009, proposed):
  high    the chunk is tagged with the person's customer ID, or the chunk contains at least one
          STRONG identifier (email, phone, IBAN, customer ID). Every hit in that chunk is high,
          because the strong identifier tells us which of two same-named people it is.
  review  the chunk only contains WEAK identifiers (name forms). It might be a namesake, so a
          human decides. Erase never acts on review hits.

"Nearby" currently means "in the same chunk". Chunks are short (DECISIONS.md 004); once long
documents are split, this becomes a character window.
"""

from __future__ import annotations

from collections.abc import Iterable

from erasure_proof.find.content import find_in_text
from erasure_proof.find.hits import Confidence, Hit
from erasure_proof.find.metadata import owned_by
from erasure_proof.profile import Profile
from erasure_proof.stores.base import Store

__all__ = ["Hit", "find"]


def find(profile: Profile, stores: Iterable[Store]) -> list[Hit]:
    hits: list[Hit] = []
    for store in stores:
        for chunk in store.iter_chunks():
            owner = owned_by(chunk, profile)
            matches = find_in_text(chunk.text, profile)
            if owner is None and not matches:
                continue

            strong = owner is not None or any(m.variant.strength == "strong" for m in matches)
            confidence: Confidence = "high" if strong else "review"

            if owner is not None:
                hits.append(
                    Hit(
                        store.location,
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
                hits.append(
                    Hit(
                        store.location,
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
    return hits
