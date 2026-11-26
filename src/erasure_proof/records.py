"""Record types shared by every part of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_CORE_FIELDS = ("chunk_id", "doc_id", "owner_id", "text")

# Metadata key for records built from other records: a list of the source chunk_ids. A semantic
# cache entry sets it to the chunks its answer came from, so Find can flag the entry when one of
# those chunks is the person's, even if the answer never names them (DECISIONS.md 013).
DERIVED_FROM = "derived_from"


@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of a document, as stored in the vector database."""

    chunk_id: str
    doc_id: str
    owner_id: str | None
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "owner_id": self.owner_id,
            "text": self.text,
            **self.metadata,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> Chunk:
        metadata = {k: v for k, v in payload.items() if k not in _CORE_FIELDS}
        return cls(
            chunk_id=payload["chunk_id"],
            doc_id=payload["doc_id"],
            owner_id=payload.get("owner_id"),
            text=payload["text"],
            metadata=metadata,
        )
