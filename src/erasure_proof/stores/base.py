"""The contract every store adapter meets.

The core pipeline (find, erase, verify) only talks to stores through this interface, so adding
a new database means writing one adapter. The same small contract covers the vector database,
the semantic cache, the query log and the source files: each is a list of records with text,
an optional owner tag and, for derived records, the chunk IDs they came from.

Chunk IDs must be unique across all stores scanned together, because `derived_from` refers to
them by ID alone. The adapters keep them apart by shape: "doc-0001#0" (vector chunk),
"doc-0001.txt" (file), "q-…" (query log), "c-…" (cache entry).

Within one store, `iter_chunks` must give every record its own chunk ID, because Erase addresses
records by it. Where the data repeats one ("0" in every document, a chat session's ID on each of
its questions), the store adds what tells them apart, and `cited_id` gives the ID as written.

Optional attribute: `lossless_delete = True` marks a store whose records are rebuildable
copies (the semantic cache). Find treats every hit in it as high (DECISIONS.md 013.1).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Protocol

from erasure_proof.embed import Embedder
from erasure_proof.records import Chunk


def cited_id(store: Store, chunk_id: str) -> str:
    """The ID other records use for this one (`derived_from`), and the report too."""
    of = getattr(store, "cited_id", None)
    return of(chunk_id) if of else chunk_id


class Store(Protocol):
    @property
    def location(self) -> str:
        """Stable name for this store, written into the deletion report."""
        ...

    def iter_chunks(self) -> Iterator[Chunk]:
        """Yield every record in the store. Find needs to see everything, not just the top-k."""
        ...

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None: ...

    def replace_chunks(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        """Overwrite records in place (same chunk_id) with new text, e.g. after redaction.

        Stores that keep vectors must re-embed: the old vector was computed from the text with
        the person in it, and embeddings can be inverted back to text.
        """
        ...
