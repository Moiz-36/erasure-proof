"""The semantic cache: answers already given, reused when a similar question comes in.

A cached answer is built from retrieved chunks, so it can carry a person's data even when it
never names them ("The customer was charged twice; the refund went out on Monday."). Matching
the text can't find that. So every entry records which chunks it was built from
(`derived_from`), and Find flags an entry when one of its source chunks is the person's
(DECISIONS.md 013). That is "invalidate by source", not by text.

Stored as its own Qdrant collection: the vector is the embedded question, the payload is a
Chunk whose text is "Q: …\\nA: …". Question and answer are kept only inside `text`, not as extra
payload fields, so there is exactly one copy of the personal data per entry to find and erase.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from qdrant_client import QdrantClient

from erasure_proof.embed import Embedder
from erasure_proof.records import DERIVED_FROM, Chunk
from erasure_proof.stores.qdrant import QdrantStore

DEFAULT_THRESHOLD = 0.95


def entry_text(query: str, answer: str) -> str:
    return f"Q: {query}\nA: {answer}"


def split_entry(text: str) -> tuple[str, str]:
    query, _, answer = text.partition("\nA: ")
    return query.removeprefix("Q: "), answer


class SemanticCache:
    # Every entry can be rebuilt by answering the question again, so dropping one by mistake
    # loses nothing. Find makes every hit here high (DECISIONS.md 013.1).
    lossless_delete = True

    def __init__(
        self,
        client: QdrantClient,
        collection: str = "semantic_cache",
        derived_location: str | None = None,
    ) -> None:
        self._points = QdrantStore(client, collection)
        # Where the chunk_ids in `derived_from` live ("qdrant:documents"). Find then resolves
        # provenance against that store only, so another store reusing a chunk_id can't
        # change an entry's confidence. None: any store with that chunk_id.
        self.derived_location = derived_location

    @property
    def location(self) -> str:
        return f"cache:{self._points.collection}"

    def exists(self) -> bool:
        return self._points.client.collection_exists(self._points.collection)

    def compact(self, timeout: float = 300.0) -> bool:
        """The cache is a Qdrant collection too: invalidated entries stay on disk until this."""
        return self.exists() and self._points.compact(timeout)

    @property
    def compaction_checked(self) -> bool:
        return self._points.compaction_checked

    def snapshots(self) -> list[str]:
        return self._points.snapshots() if self.exists() else []

    def recreate(self, dim: int) -> None:
        self._points.recreate(dim)

    def ensure(self, dim: int) -> None:
        if not self.exists():
            self._points.recreate(dim)

    def put(
        self,
        entry_id: str,
        query: str,
        query_vector: Sequence[float],
        answer: str,
        sources: Sequence[str],
    ) -> None:
        """Store an answer with the chunk IDs it was built from."""
        chunk = Chunk(
            chunk_id=entry_id,
            doc_id=entry_id,
            owner_id=None,
            text=entry_text(query, answer),
            metadata={DERIVED_FROM: list(sources)},
        )
        self._points.upsert([chunk], [query_vector])

    def put_if_current(
        self,
        entry_id: str,
        query: str,
        query_vector: Sequence[float],
        answer: str,
        sources: Sequence[Chunk],
        store: QdrantStore,
    ) -> bool:
        """Store an answer unless one of its sources changed while it was being written (G10).

        A model can take half a minute. If a source is erased meanwhile, the answer still holds
        what it said, and once the source is gone Find can't tie the entry to anyone. The check
        comes after the write on purpose: a source erased later than the check finds the entry
        already there, and the erasure's own last pass (E23) drops it.
        """
        cited = [store.cited_id(c.chunk_id) for c in sources]
        self.put(entry_id, query, query_vector, answer, cited)
        now = store.get_chunks([c.chunk_id for c in sources])
        if all(now.get(c.chunk_id) == c for c in sources):
            return True
        self.delete_chunks([entry_id])
        return False

    def lookup(
        self, query_vector: Sequence[float], threshold: float = DEFAULT_THRESHOLD
    ) -> Chunk | None:
        """The cached entry for a near-identical question, or None on a cache miss."""
        if not self.exists() or self._points.count() == 0:
            return None
        best = self._points.search(query_vector, k=1)
        if best and best[0][1] >= threshold:
            return best[0][0]
        return None

    def count(self) -> int:
        return self._points.count()

    def iter_chunks(self) -> Iterator[Chunk]:
        if self.exists():
            yield from self._points.iter_chunks()

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        self._points.delete_chunks(chunk_ids)

    def replace_chunks(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        # The cache vector is the embedded question, so re-embed the (redacted) question only.
        if chunks:
            vectors = embedder.embed([split_entry(c.text)[0] for c in chunks])
            self._points.overwrite(chunks, vectors)
