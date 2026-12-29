"""Qdrant adapter."""

from __future__ import annotations

import os
import random
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Any
from urllib.request import getproxies

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from erasure_proof.embed import Embedder
from erasure_proof.errors import ErasureProofError
from erasure_proof.net import is_local
from erasure_proof.records import Chunk

# Qdrant point IDs must be UUIDs or integers. Deriving them from chunk_id with uuid5 means the
# same chunk always gets the same point ID, so deletes and re-embeds can address it directly.
_POINT_NAMESPACE = uuid.UUID("6f1c3f0e-8a52-4c6e-9d1b-2b7f5f0e3a41")
_SCROLL_PAGE = 256
# G12: Qdrant refuses a request over 32 MB by default, about 4,000 chunks in one upsert.
UPSERT_BATCH = 256
# FINDINGS T1: a secret, so from the environment (or the company's secret store through it),
# never a command-line flag that ends up in shell history and `ps`.
API_KEY_ENV = "QDRANT_API_KEY"


# FINDINGS F8: a dropped connection or a busy server mid-erasure used to stop the run halfway.
# Every data call is idempotent (fixed point IDs, deletes by ID or filter, scrolls by offset),
# so a failed one is just made again: 3 tries, waits of about 0.5 s then 1 s, with jitter.
TRIES = 3
TIMEOUT = 30  # seconds; the client's own 5 is too short for a busy server to make a collection
_RETRY_STATUS = {429, 502, 503, 504}


def _backoff(seconds: float) -> None:
    time.sleep(seconds)


def _transient(e: Exception) -> bool:
    if isinstance(e, ResponseHandlingException):  # no answer: connection lost, timeout
        return True
    return isinstance(e, UnexpectedResponse) and e.status_code in _RETRY_STATUS


def _retry(call, *args, **kwargs):
    for attempt in range(TRIES):
        try:
            return call(*args, **kwargs)
        except Exception as e:
            if attempt == TRIES - 1 or not _transient(e):
                raise
            _backoff(0.5 * 2**attempt * random.uniform(0.5, 1.0))
    raise AssertionError("unreachable")


# Compaction lowers the vacuum thresholds to these, then puts the collection's own back (017).
# 100 is the smallest vacuum_min_vector_number Qdrant accepts: a segment with fewer points is
# never vacuumed, so `compact` rewrites those in other ways (G18).
COMPACT_THRESHOLD = 0.0001
COMPACT_MIN_VECTORS = 100
REWRITE_ALL_BELOW = 10_000  # points
QDRANT_DEFAULTS = (0.2, 1000)  # deleted_threshold, vacuum_min_vector_number


# A21: the threshold while a small collection's payloads are moved to or from disk and back. It
# says which way they were, and it is on the server, so whoever comes after a killed run can tell.
PAYLOADS_WERE_ON_DISK = {0.0002: False, 0.0003: True}


def left_lowered(optimizer_config) -> bool:
    """An earlier run was killed mid-compaction: these are compaction's own values (F5)."""
    return optimizer_config.deleted_threshold in (COMPACT_THRESHOLD, *PAYLOADS_WERE_ON_DISK)


def restore_values(before) -> tuple[float, int]:
    """What to put back after compacting, from the optimizer config read before (F5).

    If that config already holds compaction's own lowered values, an earlier run was killed
    between lowering and restoring. Putting those back would make them permanent (every write
    to the collection triggers a vacuum), so Qdrant's defaults are restored instead.
    """
    if left_lowered(before):
        return QDRANT_DEFAULTS
    return before.deleted_threshold, before.vacuum_min_vector_number


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str = "documents") -> None:
        self.client = client
        self.collection = collection
        self._forget()
        self.compaction_checked = True  # False: `compact` couldn't see the segments (G18)

    def _forget(self) -> None:
        # G14: points another tool created have IDs that aren't uuid5(chunk_id). Their real IDs
        # are remembered as they are read, so erasing addresses the point that exists.
        self._foreign: dict[str, int | str] = {}
        self._repeated: set[str] | None = None  # A7: chunk IDs of several points; None: not read
        self._as_stored: dict[str, dict[str, Any]] = {}  # payload values a Chunk holds otherwise

    @classmethod
    def connect(cls, url: str | None = None, collection: str = "documents") -> QdrantStore:
        """Connect to a Qdrant server, or to an in-memory instance when url is None or ':memory:'.

        With QDRANT_API_KEY set, it is sent on every request (T1): a Qdrant reachable from the
        network without a key lets anyone read everyone, or re-insert an erased person.
        """
        if url is None or url == ":memory:":
            return cls(QdrantClient(location=":memory:"), collection)
        api_key = os.environ.get(API_KEY_ENV) or None
        direct = {}
        if is_local(url):
            # T25: no proxy to localhost. The client's version check is a request of its own, with
            # the API key in it, and can't be told to skip a proxy: so no check when there is one.
            direct = {"trust_env": False, "check_compatibility": not getproxies()}
        return cls(QdrantClient(url=url, api_key=api_key, timeout=TIMEOUT, **direct), collection)

    @property
    def location(self) -> str:
        return f"qdrant:{self.collection}"

    def recreate(self, dim: int) -> None:
        self._forget()
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    def replace_all(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]], dim: int):
        """Make these chunks the whole collection, without ever emptying it (G11).

        The new points go in first, then whatever isn't one of them is deleted. If the upload
        fails, the old index is still there and `index` can be run again. Only a collection
        made for another vector size has to be created anew.
        """
        if not self.client.collection_exists(self.collection) or self._dim() != dim:
            self.recreate(dim)
        self.upsert(chunks, vectors)
        new = {point_id(c.chunk_id) for c in chunks}
        stale = [i for i in self._stored_ids() if str(i) not in new]
        for i in range(0, len(stale), UPSERT_BATCH):
            _retry(
                self.client.delete,
                self.collection,
                points_selector=models.PointIdsList(points=stale[i : i + UPSERT_BATCH]),
                wait=True,
            )
        self._forget()

    def _dim(self) -> int | None:
        vectors = _retry(self.client.get_collection, self.collection).config.params.vectors
        return getattr(vectors, "size", None)  # named vectors: not a collection of ours

    def check_vectors(self, dim: int) -> None:
        """Raise unless vectors of this size can be written here (A16).

        Redacting re-embeds, after the first deletes. Another size, or named vectors, would stop
        the run there.
        """
        size = self._dim()
        if size != dim:
            has = "named vectors" if size is None else f"vectors of size {size}"
            raise ErasureProofError(
                f"{self.location} has {has}, but this tool's model makes one of size {dim}, so "
                "redacted text couldn't be stored. Nothing was changed"
            )

    def _stored_ids(self) -> list[int | str]:
        ids, offset = [], None
        while True:
            points, offset = _retry(
                self.client.scroll,
                self.collection,
                limit=_SCROLL_PAGE,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            ids += [p.id for p in points]
            if offset is None:
                return ids

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """These chunks as they are stored now; a missing one is left out."""
        if not chunk_ids:
            return {}
        points = _retry(
            self.client.retrieve,
            self.collection,
            ids=self._real_ids(chunk_ids),
            with_payload=True,
        )
        return {c.chunk_id: c for c in map(self._chunk, points)}

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self._write(
            [
                models.PointStruct(id=point_id(c.chunk_id), vector=list(v), payload=c.to_payload())
                for c, v in zip(chunks, vectors, strict=True)
            ]
        )

    def overwrite(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Replace records that were read from this collection, at the IDs they really have."""
        self._write(
            [
                models.PointStruct(
                    id=self._real_id(c.chunk_id),
                    vector=list(v),
                    payload=c.to_payload() | self._as_stored.get(c.chunk_id, {}),
                )
                for c, v in zip(chunks, vectors, strict=True)
            ]
        )

    def _write(self, points: Sequence[models.PointStruct]) -> None:
        for i in range(0, len(points), UPSERT_BATCH):
            _retry(
                self.client.upsert,
                self.collection,
                points=points[i : i + UPSERT_BATCH],
                wait=True,
            )

    def _chunk(self, point) -> Chunk:
        try:
            chunk = Chunk.from_payload(point.payload or {})
        except ErasureProofError as e:
            raise ErasureProofError(f"{self.location}, point {point.id}: {e}") from None
        cid, stored = chunk.chunk_id, {}
        if self._foreign.get(cid, point.id) != point.id:  # a second one, written since the scan
            self._repeated = (self._repeated or set()) | {cid}
        if self._repeated and cid in self._repeated:
            chunk = replace(chunk, chunk_id=f"{cid} (point {point.id})")
            stored["chunk_id"] = cid
        if point.payload.get("owner_id") != chunk.owner_id:
            stored["owner_id"] = point.payload["owner_id"]
        if stored:
            self._as_stored[chunk.chunk_id] = stored
        if str(point.id) != point_id(chunk.chunk_id):
            self._foreign[chunk.chunk_id] = point.id
        return chunk

    def cited_id(self, chunk_id: str) -> str:
        """The chunk ID as the payload has it, where several points share one (A7)."""
        return self._as_stored.get(chunk_id, {}).get("chunk_id", chunk_id)

    def _find_repeated(self) -> set[str]:
        seen: set[str] = set()
        repeated: set[str] = set()
        offset = None
        while True:
            points, offset = _retry(
                self.client.scroll,
                self.collection,
                limit=_SCROLL_PAGE,
                offset=offset,
                with_payload=["chunk_id"],
                with_vectors=False,
            )
            for p in points:
                cid = (p.payload or {}).get("chunk_id")
                if isinstance(cid, str):  # anything else is refused when the point is read
                    (repeated if cid in seen else seen).add(cid)
            if offset is None:
                return repeated

    def foreign_ids(self, chunk_ids: Sequence[str]) -> dict[str, str]:
        """The real point IDs of those of these chunks that this tool didn't create (G14)."""
        return {c: str(self._foreign[c]) for c in chunk_ids if c in self._foreign}

    def _real_id(self, chunk_id: str) -> int | str:
        return self._foreign.get(chunk_id, point_id(chunk_id))

    def _real_ids(self, chunk_ids: Sequence[str]) -> list[int | str]:
        return [self._real_id(c) for c in chunk_ids]

    def search(self, vector: Sequence[float], k: int = 5) -> list[tuple[Chunk, float]]:
        response = _retry(
            self.client.query_points,
            self.collection,
            query=list(vector),
            limit=k,
            with_payload=True,
        )
        return [(self._chunk(p), p.score) for p in response.points]

    def iter_chunks(self) -> Iterator[Chunk]:
        if self._repeated is None:
            self._repeated = self._find_repeated()
        offset = None
        while True:
            points, offset = _retry(
                self.client.scroll,
                self.collection,
                limit=_SCROLL_PAGE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                yield self._chunk(p)
            if offset is None:
                return

    def count(self) -> int:
        return _retry(self.client.count, self.collection, exact=True).count

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        _retry(
            self.client.delete,
            self.collection,
            points_selector=models.PointIdsList(points=self._real_ids(chunk_ids)),
            wait=True,
        )
        for c in chunk_ids:
            self._foreign.pop(c, None)

    def replace_chunks(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        """Re-embed and overwrite, at the point IDs the records already have."""
        if chunks:
            self.overwrite(chunks, embedder.embed([c.text for c in chunks]))

    def get_vectors(self, chunk_ids: Sequence[str]) -> dict[str, list[float]]:
        """The stored vectors of these chunks. Verify uses them as similarity probes."""
        if not chunk_ids:
            return {}
        points = _retry(
            self.client.retrieve,
            self.collection,
            ids=self._real_ids(chunk_ids),
            with_payload=True,
            with_vectors=True,
        )
        # Named vectors: nothing to compare with. A run is refused before it needs them (A16).
        return {self._chunk(p).chunk_id: p.vector for p in points if isinstance(p.vector, list)}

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

        G18: Qdrant never vacuums a segment under 100 points, so a small collection, or the small
        segment a redaction was just written to, kept the text. Those are merged into the next
        one, and a lone one is rewritten by changing where its payloads are stored, and back.
        Then the server is asked whether any segment still holds deleted points; if so, this raises.

        Not covered: the write-ahead log, which keeps the original insert until about
        wal_capacity_mb of later writes have rotated it out, and snapshots taken before the
        erasure. `snapshots()` lists those for the report. Returns False when there's no server.
        """
        if not self.on_server:
            return False
        before = _retry(self.client.get_collection, self.collection).config.optimizer_config
        threshold, minimum = restore_values(before)  # F5: not a killed run's lowered values
        was_on_disk = PAYLOADS_WERE_ON_DISK.get(before.deleted_threshold)
        if was_on_disk is not None:
            self._store_payloads(on_disk=was_on_disk)
        # 0: Qdrant decides
        segments = 0 if left_lowered(before) else before.default_segment_number
        _retry(
            self.client.update_collection,
            self.collection,
            optimizers_config=models.OptimizersConfigDiff(
                deleted_threshold=COMPACT_THRESHOLD, vacuum_min_vector_number=COMPACT_MIN_VECTORS
            ),
        )
        try:
            self._wait_until_optimized(timeout)
            self._rewrite_small_segments(timeout)
        finally:
            _retry(
                self.client.update_collection,
                self.collection,
                optimizers_config=models.OptimizersConfigDiff(
                    deleted_threshold=threshold,
                    vacuum_min_vector_number=minimum,
                    default_segment_number=segments,
                ),
            )
        found = self._segments()
        self.compaction_checked = found is not None
        if left := sum(deleted for _, deleted in found or ()):
            raise ErasureProofError(f"{left} deleted point(s) are still in the segment files")
        return True

    def _segments(self) -> list[tuple[int, int]] | None:
        """(live points, deleted points) per segment, or None if the server doesn't show them:
        a cluster lists only its own shards, and an API key may not allow telemetry."""
        try:
            # Plain JSON: the client's own telemetry model rejects what this server version sends.
            answer = self.client.http.service_api.api_client.request(
                type_=dict, method="GET", url="/telemetry", params={"details_level": "4"}
            )
            collections = answer["result"]["collections"]["collections"]
            (found,) = [c for c in collections if c["id"] == self.collection]
            if any(s.get("remote") or not s.get("local") for s in found["shards"]):
                return None
            infos = [s["info"] for shard in found["shards"] for s in shard["local"]["segments"]]
            return [(i["num_points"], i["num_deleted_vectors"]) for i in infos]
        except (ResponseHandlingException, UnexpectedResponse, LookupError, TypeError, ValueError):
            return None  # refused, unreachable, or in a shape this version doesn't know

    def _rewrite_small_segments(self, timeout: float) -> None:
        def left() -> list[tuple[int, int]]:
            found = self._segments() or []
            return found if any(deleted for _, deleted in found) else []

        if len(found := left()) > 1:
            big = sum(points >= COMPACT_MIN_VECTORS for points, _ in found)
            _retry(
                self.client.update_collection,
                self.collection,
                optimizers_config=models.OptimizersConfigDiff(
                    default_segment_number=min(max(big, 1), len(found) - 1)  # smallest go first
                ),
            )
            self._wait_until_optimized(timeout)
        # Rewrites every segment, so only for a collection where that costs nothing.
        if (found := left()) and sum(points for points, _ in found) < REWRITE_ALL_BELOW:
            # Not the vectors' on_disk: once set it can't be unset, and Qdrant refuses a snapshot
            # whose vector settings differ from the collection's.
            params = _retry(self.client.get_collection, self.collection).config.params
            kept = bool(params.on_disk_payload)
            (marker,) = [t for t, was in PAYLOADS_WERE_ON_DISK.items() if was == kept]
            _retry(
                self.client.update_collection,
                self.collection,
                optimizers_config=models.OptimizersConfigDiff(deleted_threshold=marker),
            )
            try:
                self._store_payloads(on_disk=not kept)
                self._wait_until_optimized(timeout)
            finally:
                self._store_payloads(on_disk=kept)
            self._wait_until_optimized(timeout)

    def _store_payloads(self, *, on_disk: bool) -> None:
        _retry(
            self.client.update_collection,
            self.collection,
            collection_params=models.CollectionParamsDiff(on_disk_payload=on_disk),
        )

    def _wait_until_optimized(self, timeout: float) -> None:
        # The optimizer starts asynchronously after the config change, so one "green" right
        # away proves nothing. Wait for two green readings a second apart.
        t0, greens = time.monotonic(), 0
        time.sleep(1)
        while time.monotonic() - t0 < timeout:
            status = _retry(self.client.get_collection, self.collection).status
            greens = greens + 1 if status == models.CollectionStatus.GREEN else 0
            if greens >= 2:
                return
            time.sleep(1)
        raise TimeoutError(f"{self.location}: optimizer did not finish in {timeout:.0f}s")

    def snapshots(self) -> list[str]:
        """Names of this collection's snapshots. Ones taken before an erasure still hold it."""
        if not self.on_server:
            return []
        return [s.name for s in _retry(self.client.list_snapshots, self.collection)]

    def delete_by_owner(self, owner_id: str) -> int:
        """Delete every point whose metadata names this owner. Returns how many were deleted."""
        owner_filter = models.Filter(
            must=[models.FieldCondition(key="owner_id", match=models.MatchValue(value=owner_id))]
        )
        n = _retry(self.client.count, self.collection, count_filter=owner_filter, exact=True).count
        _retry(
            self.client.delete,
            self.collection,
            points_selector=models.FilterSelector(filter=owner_filter),
            wait=True,
        )
        return n
