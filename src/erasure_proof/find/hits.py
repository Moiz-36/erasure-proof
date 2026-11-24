"""What Find returns: one Hit per place a person was found."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Confidence = Literal["high", "review"]


@dataclass(frozen=True)
class Hit:
    """One trace of the person in one chunk.

    location     the store it was found in ("qdrant:documents")
    chunk_id     the chunk, so Erase can address it
    source       "metadata" (owner tag) or "content" (found in the text)
    kind         which identifier matched: name, email, phone, iban, customer_id
    rule         which variant rule produced the match ("initial", "salutation", ...)
    span         (start, end) character offsets in the chunk text; None for metadata hits.
                 Erase uses this to redact exactly the mention.
    matched_text the text as written in the chunk. Personal data: kept in memory for Erase,
                 never written to the deletion report (DECISIONS.md 005).
    confidence   "high" -> Erase may act on it; "review" -> goes to the human review list
    """

    location: str
    chunk_id: str
    doc_id: str
    source: Literal["metadata", "content"]
    kind: str
    rule: str
    span: tuple[int, int] | None
    matched_text: str
    confidence: Confidence
