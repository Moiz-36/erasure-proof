"""The query log: every question users asked the RAG system, one JSON object per line.

People type names, emails and phone numbers into a chat box ("open tickets for
fred.hernandez@example.net"), and a customer asking about themselves is logged under their own
user ID. Both are personal data that outlive a delete in the vector database.

Row format: {"id": "q-…", "ts": "2026-…", "user_id": "P01" or null, "query": "…"}.
`user_id` becomes the record's owner tag, so Find's metadata match covers self-service queries
("Why was I charged twice?") that contain no identifier at all.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

from erasure_proof.records import Chunk


class QueryLogStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @property
    def location(self) -> str:
        return f"querylog:{self.path.as_posix()}"

    def append(
        self,
        query: str,
        user_id: str | None = None,
        *,
        entry_id: str | None = None,
        ts: str | None = None,
    ) -> str:
        """Log one query and return its ID."""
        row = {
            "id": entry_id or f"q-{uuid.uuid4().hex[:12]}",
            "ts": ts or datetime.now(UTC).isoformat(timespec="seconds"),
            "user_id": user_id,
            "query": query,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row["id"]

    def _rows(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def iter_chunks(self) -> Iterator[Chunk]:
        for row in self._rows():
            yield Chunk(
                chunk_id=row["id"],
                doc_id=row["id"],
                owner_id=row.get("user_id"),
                text=row["query"],
                metadata={"ts": row.get("ts")},
            )

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        """Rewrite the log without these rows.

        Written to a temporary file and swapped in with os.replace, so a crash halfway leaves
        either the old log or the new one, never a half-written file.
        """
        drop = set(chunk_ids)
        if not drop or not self.path.exists():
            return
        keep = [row for row in self._rows() if row["id"] not in drop]
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for row in keep:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)
