"""Record types shared by every part of the pipeline."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

from erasure_proof.errors import ErasureProofError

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

    def __post_init__(self) -> None:
        object.__setattr__(self, "owner_id", _owner(self.owner_id))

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
        # G14: a collection written by another tool. Say so, instead of a KeyError in Find.
        missing = [k for k in ("chunk_id", "doc_id", "text") if not isinstance(payload.get(k), str)]
        if missing:
            raise ErasureProofError(
                f"its payload has no text field {', '.join(missing)}: it wasn't written in this "
                "tool's format (chunk_id, doc_id, text, owner_id), so it can't be searched"
            )
        metadata = {k: v for k, v in payload.items() if k not in _CORE_FIELDS}
        return cls(
            chunk_id=payload["chunk_id"],
            doc_id=payload["doc_id"],
            owner_id=payload.get("owner_id"),
            text=payload["text"],
            metadata=metadata,
        )


def _owner(value: Any) -> str | None:
    """An owner tag as text. Loaders write numbers (A15), and "" where nobody is tagged (A20)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)  # 77.0: one missing owner makes a whole column floats
    if value is not None and not isinstance(value, str | int | float):
        raise ErasureProofError(f"its owner_id is a {type(value).__name__}, not text or a number")
    return None if value is None or not str(value).strip() else str(value)


# Where a string sits in a chunk's metadata: ("people", 0, "mail"). () means the chunk's text.
Path = tuple[str | int, ...]


def payload_fields(chunk: Chunk) -> Iterator[tuple[Path, str]]:
    """Every string and whole number in the metadata, however deep (G9), as (path, text).

    `derived_from` is left out: it holds chunk IDs, and redacting one would break provenance.
    """

    def walk(value: Any, path: Path) -> Iterator[tuple[Path, str]]:
        if isinstance(value, dict):
            for k, v in value.items():
                yield from walk(v, (*path, k))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                yield from walk(v, (*path, i))
        elif isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool)):
            yield path, str(value)

    for k, v in chunk.metadata.items():
        if k != DERIVED_FROM:
            yield from walk(v, (k,))


def with_fields(chunk: Chunk, new: dict[Path, str]) -> Chunk:
    """A copy of the chunk with these fields replaced; () is the text."""

    def swap(value: Any, path: Path) -> Any:
        if path in new:
            return new[path]
        if isinstance(value, dict):
            return {k: swap(v, (*path, k)) for k, v in value.items()}
        if isinstance(value, list):
            return [swap(v, (*path, i)) for i, v in enumerate(value)]
        return value

    metadata = {k: swap(v, (k,)) for k, v in chunk.metadata.items()}
    return replace(chunk, text=new.get((), chunk.text), metadata=metadata)
