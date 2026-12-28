"""What Find returns: one Hit per place a person was found."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from erasure_proof.records import Path

Confidence = Literal["high", "review"]


@dataclass(frozen=True)
class Hit:
    """One trace of the person in one chunk.

    location     the store it was found in ("qdrant:documents")
    chunk_id     the chunk, so Erase can address it
    source       "metadata" (owner tag), "content" (found in the text), "payload" (found in
                 another payload field, see `field`; G9), or "derived" (the
                 record was built from a chunk that was hit, DECISIONS.md 013), or "document"
                 (only its doc_id ties it to the person, and others use that ID too; T20)
    kind         which identifier matched: name, email, phone, iban, customer_id, or
                 "provenance" for derived hits
    rule         which variant rule produced the match ("initial", "salutation", ...)
    span         (start, end) character offsets in the chunk text; None for metadata and
                 derived hits.
                 Erase uses this to redact exactly the mention.
    matched_text the text as written in the chunk. Personal data: kept in memory for Erase,
                 never written to the deletion report (DECISIONS.md 005). Empty for derived
                 hits: the record may hold the person's data without naming them.
    confidence   "high" -> Erase may act on it; "review" -> goes to the human review list
    spread       True when the hit was "review" on its own and raised to high because another
                 chunk of the same document had a high hit (DECISIONS.md 019). Kept so the
                 report can say why a name-only mention was acted on.
    """

    location: str
    chunk_id: str
    doc_id: str
    source: Literal["metadata", "content", "payload", "derived", "document"]
    kind: str
    rule: str
    span: tuple[int, int] | None
    matched_text: str
    confidence: Confidence
    spread: bool = False
    field: Path = ()  # the payload field the span is in; () is the chunk's text
