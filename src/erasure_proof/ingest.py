"""Load documents, split them into chunks and index them."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from erasure_proof.embed import Embedder
from erasure_proof.records import Chunk
from erasure_proof.stores.qdrant import QdrantStore

_METADATA_FIELDS = ("doc_type", "lang")


def load_documents(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_chunks(documents: Sequence[dict[str, Any]]) -> list[Chunk]:
    # One chunk per document for now: the Phase 1 documents are short. See DECISIONS.md 004.
    return [
        Chunk(
            chunk_id=f"{d['doc_id']}#0",
            doc_id=d["doc_id"],
            owner_id=d.get("owner_id"),
            text=d["text"],
            metadata={k: d[k] for k in _METADATA_FIELDS if k in d},
        )
        for d in documents
    ]


def index(
    store: QdrantStore,
    embedder: Embedder,
    chunks: Sequence[Chunk],
    vectors: Sequence[Sequence[float]] | None = None,
) -> None:
    """Replace the collection's contents with these chunks.

    Pass precomputed vectors to re-index the same data several times without re-embedding it.
    """
    if vectors is None:
        vectors = embedder.embed([c.text for c in chunks])
    store.recreate(embedder.dim)
    store.upsert(chunks, vectors)
