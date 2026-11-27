"""Qdrant adapter."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator, Sequence

from qdrant_client import QdrantClient, models

from erasure_proof.embed import Embedder
from erasure_proof.records import Chunk

# Qdrant point IDs must be UUIDs or integers. Deriving them from chunk_id with uuid5 means the
# same chunk always gets the same point ID, so deletes and re-embeds can address it directly.
_POINT_NAMESPACE = uuid.UUID("6f1c3f0e-8a52-4c6e-9d1b-2b7f5f0e3a41")
_SCROLL_PAGE = 256


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str = "documents") -> None:
        self.client = client
        self.collection = collection

    @classmethod
    def connect(cls, url: str | None = None, collection: str = "documents") -> QdrantStore:
        """Connect to a Qdrant server, or to an in-memory instance when url is None or ':memory:'."""
        if url is None or url == ":memory:":
            return cls(QdrantClient(location=":memory:"), collection)
        return cls(QdrantClient(url=url), collection)

    @property
    def location(self) -> str:
        return f"qdrant:{self.collection}"

    def recreate(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.client.upsert(
            self.collection,
            points=[
                models.PointStruct(id=point_id(c.chunk_id), vector=list(v), payload=c.to_payload())
                for c, v in zip(chunks, vectors, strict=True)
            ],
            wait=True,
        )

    def search(self, vector: Sequence[float], k: int = 5) -> list[tuple[Chunk, float]]:
        response = self.client.query_points(
            self.collection, query=list(vector), limit=k, with_payload=True
        )
        return [(Chunk.from_payload(p.payload or {}), p.score) for p in response.points]

    def iter_chunks(self) -> Iterator[Chunk]:
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=_SCROLL_PAGE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                yield Chunk.from_payload(p.payload or {})
            if offset is None:
                return

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        self.client.delete(
            self.collection,
            points_selector=models.PointIdsList(points=[point_id(c) for c in chunk_ids]),
            wait=True,
        )

    def replace_chunks(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        """Re-embed and overwrite. Same point IDs (uuid5 of chunk_id), so upsert replaces."""
        if chunks:
            self.upsert(chunks, embedder.embed([c.text for c in chunks]))

    def get_vectors(self, chunk_ids: Sequence[str]) -> dict[str, list[float]]:
        """The stored vectors of these chunks. Verify uses them as similarity probes."""
        if not chunk_ids:
            return {}
        points = self.client.retrieve(
            self.collection,
            ids=[point_id(c) for c in chunk_ids],
            with_payload=True,
            with_vectors=True,
        )
        return {(p.payload or {})["chunk_id"]: list(p.vector) for p in points}

    # ---- physical deletion (DECISIONS.md 017) ----

    @property
    def on_server(self) -> bool:
        """True for a Qdrant server. The in-memory and local-file clients have no segments."""
        opts = getattr(self.client, "init_options", {}) or {}
        return opts.get("location") != ":memory:" and opts.get("path") is None

    def compact(self, timeout: float = 300.0) -> bool:
        """Make Qdrant rewrite segments that hold deleted points, so the bytes leave the disk.

        A Qdrant delete only marks a point as deleted: its text and vector stay in the segment
        files until the vacuum optimizer rewrites the segment, which by default needs 20% of a
        segment deleted (measured: `python -m benchmark physical`). This lowers the thresholds,
        waits for the optimizer to finish, and puts the collection's own settings back.

        Not covered: the write-ahead log, which keeps the original insert until about
        wal_capacity_mb of later writes have rotated it out, and snapshots taken before the
        erasure. `snapshots()` lists those for the report. Returns False when there's no server.
        """
        if not self.on_server:
            return False
        before = self.client.get_collection(self.collection).config.optimizer_config
        self.client.update_collection(
            self.collection,
            # 100 is the smallest vacuum_min_vector_number Qdrant accepts: a segment with fewer
            # points is never vacuumed. Benchmark collections are far bigger.
            optimizers_config=models.OptimizersConfigDiff(
                deleted_threshold=0.0001, vacuum_min_vector_number=100
            ),
        )
        try:
            self._wait_until_optimized(timeout)
        finally:
            self.client.update_collection(
                self.collection,
                optimizers_config=models.OptimizersConfigDiff(
                    deleted_threshold=before.deleted_threshold,
                    vacuum_min_vector_number=before.vacuum_min_vector_number,
                ),
            )
        return True

    def _wait_until_optimized(self, timeout: float) -> None:
        # The optimizer starts asynchronously after the config change, so one "green" right
        # away proves nothing. Wait for two green readings a second apart.
        t0, greens = time.monotonic(), 0
        time.sleep(1)
        while time.monotonic() - t0 < timeout:
            status = self.client.get_collection(self.collection).status
            greens = greens + 1 if status == models.CollectionStatus.GREEN else 0
            if greens >= 2:
                return
            time.sleep(1)
        raise TimeoutError(f"{self.location}: optimizer did not finish in {timeout:.0f}s")

    def snapshots(self) -> list[str]:
        """Names of this collection's snapshots. Ones taken before an erasure still hold it."""
        if not self.on_server:
            return []
        return [s.name for s in self.client.list_snapshots(self.collection)]

    def delete_by_owner(self, owner_id: str) -> int:
        """Delete every point whose metadata names this owner. Returns how many were deleted."""
        owner_filter = models.Filter(
            must=[models.FieldCondition(key="owner_id", match=models.MatchValue(value=owner_id))]
        )
        n = self.client.count(self.collection, count_filter=owner_filter, exact=True).count
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=owner_filter),
            wait=True,
        )
        return n
