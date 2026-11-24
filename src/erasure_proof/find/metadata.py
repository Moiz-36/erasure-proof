"""Metadata match: chunks whose owner tag is one of the person's customer IDs (the easy case)."""

from __future__ import annotations

from erasure_proof.profile import Profile, customer_id_key
from erasure_proof.records import Chunk


def owned_by(chunk: Chunk, profile: Profile) -> str | None:
    """Return the matching customer ID if this chunk is tagged as the person's, else None."""
    if chunk.owner_id is None:
        return None
    wanted = {customer_id_key(c): c for c in profile.customer_ids}
    return wanted.get(customer_id_key(chunk.owner_id))
