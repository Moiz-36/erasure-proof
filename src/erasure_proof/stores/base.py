"""The contract every store adapter meets.

The core pipeline (find, erase, verify) only talks to stores through this interface, so adding
a new database means writing one adapter. Phase 1 only needs to list and delete chunks; the
semantic cache, query log and source-file adapters in Phase 2 will extend this contract.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Protocol

from erasure_proof.records import Chunk


class Store(Protocol):
    @property
    def location(self) -> str:
        """Stable name for this store, written into the deletion report."""
        ...

    def iter_chunks(self) -> Iterator[Chunk]:
        """Yield every record in the store. Find needs to see everything, not just the top-k."""
        ...

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None: ...
