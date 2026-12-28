"""The query log: every question users asked the RAG system, one JSON object per line.

People type names, emails and phone numbers into a chat box ("open tickets for
fred.hernandez@example.net"), and a customer asking about themselves is logged under their own
user ID. Both are personal data that outlive a delete in the vector database.

Row format: {"id": "q-…", "ts": "2026-…", "user_id": "P01" or null, "query": "…"}.
`user_id` becomes the record's owner tag, so Find's metadata match covers self-service queries
("Why was I charged twice?") that contain no identifier at all.

Robustness (attack report 2026-12-08, #5 and #6):
  - A line that isn't a JSON row (cut off by a crash, written by hand) is still a record: its
    raw text is scanned, and it can be deleted or redacted like any row. Its ID is a hash of
    the line, "raw:…", so it is the same in every round.
  - Appending and rewriting take the same lock (`<log>.lock`), so a question logged while an
    erasure rewrites the file waits instead of being lost. Another program writing this log
    must take that lock too, or go through `QueryLogStore.append`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from erasure_proof import private
from erasure_proof.embed import Embedder
from erasure_proof.errors import ErasureProofError
from erasure_proof.records import Chunk

LOCK_TIMEOUT = 30.0  # seconds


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
        with _locked(self.path), open(self.path, "a", encoding="utf-8", opener=private.opener) as f:
            f.write(_dumps(row) + "\n")
        return row["id"]

    def check_lock(self) -> None:
        """Raise RuntimeError if another process holds the log's lock (FINDINGS E18).

        Called before an erasure deletes anything, so a busy log stops the run while nothing
        has changed, instead of failing halfway through.
        """
        with _locked(self.path):
            pass

    def _lines(self) -> Iterator[tuple[str, dict | None]]:
        """(raw line without its newline, parsed row or None if it isn't one)."""
        if self.path.exists():
            yield from _parse(self.path.read_bytes())

    def iter_chunks(self) -> Iterator[Chunk]:
        for raw, row in self._lines():
            if row is None:
                cid = _raw_id(raw)
                yield Chunk(chunk_id=cid, doc_id=cid, owner_id=None, text=raw)
                continue
            yield Chunk(
                chunk_id=row["id"],
                doc_id=row["id"],
                owner_id=row.get("user_id"),
                text=row["query"],
                metadata={"ts": row.get("ts")},
            )

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        drop = set(chunk_ids)
        if drop:
            self._rewrite(lambda cid, raw, row: None if cid in drop else raw)

    def replace_chunks(self, chunks: Sequence[Chunk], embedder: Embedder | None = None) -> None:
        new_text = {c.chunk_id: c.text for c in chunks}
        if not new_text:
            return

        def change(cid: str, raw: str, row: dict | None) -> str:
            if cid not in new_text:
                return raw
            if row is None:  # a raw line: its redacted text replaces it as it is
                return new_text[cid]
            return _dumps(row | {"query": new_text[cid]})

        self._rewrite(change)

    def _rewrite(self, change) -> None:
        """Rewrite the log line by line; `change(id, raw, row)` returns the new line or None.

        Under the lock, written to a temporary file and swapped in with os.replace, so a crash
        halfway leaves either the old log or the new one, never a half-written file. Unchanged
        lines are copied as they were.

        A writer that doesn't take the lock can still append meanwhile. Just before the swap,
        whatever was appended after the snapshot is run through `change` and carried over, so
        only a write in the last instant before os.replace could be lost.
        """
        if not self.path.exists():
            return
        with _locked(self.path):
            data = self.path.read_bytes()
            # B1: a writer may be halfway through a line. The snapshot ends at its last newline;
            # the cut-off part is read again with the tail, once the writer has finished it.
            data = data[: data.rfind(b"\n") + 1]
            out = self._changed(_parse(data), change)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            try:
                with open(
                    tmp, "w", encoding="utf-8", errors="surrogateescape", opener=private.opener
                ) as f:
                    f.writelines(line + "\n" for line in out)
                    tail = self.path.read_bytes()[len(data) :]
                    f.writelines(line + "\n" for line in self._changed(_parse(tail), change))
                private.swap_in(tmp, self.path)
            finally:
                # F13: a full disk or a failed swap leaves the old log as it was; don't also
                # leave a half-written copy of the person's queries lying next to it.
                tmp.unlink(missing_ok=True)

    @staticmethod
    def _changed(lines, change) -> list[str]:
        out = []
        for raw, row in lines:
            cid = row["id"] if row is not None else _raw_id(raw)
            new = change(cid, raw, row)
            if new is not None:
                out.append(new)
        return out


def _parse(data: bytes) -> Iterator[tuple[str, dict | None]]:
    """Split log bytes into (raw line, row or None). A line that isn't a row stays a record."""
    # G5: only b"\n" ends a row. str.splitlines() also breaks on U+2028, U+2029 and U+0085,
    # which JSON allows inside a string, so a pasted question was cut into two broken rows.
    for line in data.split(b"\n"):
        raw = line.decode("utf-8", errors="surrogateescape").rstrip("\r")
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            row = None
        ok = isinstance(row, dict) and isinstance(row.get("id"), str)
        yield raw, row if ok and isinstance(row.get("query"), str) else None


def _dumps(row: dict) -> str:
    """One log row. A lone surrogate that didn't come from a byte in the file ("\\ud83d" cut
    off an emoji) can't be written as UTF-8, so that row keeps its escapes (G6)."""
    text = json.dumps(row, ensure_ascii=False)
    try:
        text.encode("utf-8", errors="surrogateescape")
    except UnicodeEncodeError:
        return json.dumps(row)
    return text


def _raw_id(raw: str) -> str:
    # G6: a damaged line can hold bytes that aren't UTF-8, read as lone surrogates.
    data = raw.encode("utf-8", errors="surrogatepass")
    return "raw:" + hashlib.sha256(data).hexdigest()[:16]


@contextmanager
def _locked(path: Path):
    """An exclusive OS lock on `<path>.lock`, released even if the holder crashes."""
    lock = path.with_suffix(path.suffix + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    # T13: 0600, so another local user can't open it, take the lock and stall every erasure.
    # (The mode only applies when the file is created; Windows ignores it.)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "a+b") as f:
        deadline = time.monotonic() + LOCK_TIMEOUT
        while True:
            try:
                _lock(f)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise ErasureProofError(f"{path} is locked by another process") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            _unlock(f)


if sys.platform == "win32":
    import msvcrt

    def _lock(f) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(f) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(f) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(f) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
