"""Source files: the original documents a RAG system was built from.

Deleting a person's chunks from the vector database does nothing if the raw upload is still on
disk: the next re-index brings them straight back. So the source folder is a store like any
other, and Find scans it.

One file is one record. `chunk_id` is the path relative to the root ("tickets/doc-0001.txt"),
`doc_id` is the file name without its extension, so a file and the chunks indexed from it share
a doc_id. Raw files carry no owner tag, so only the content match can find a person here.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from erasure_proof.embed import Embedder
from erasure_proof.records import Chunk


class SourceFileStore:
    def __init__(self, root: Path, pattern: str = "*.txt") -> None:
        self.root = Path(root)
        self.pattern = pattern

    @property
    def location(self) -> str:
        return f"files:{self.root.as_posix()}"

    def iter_chunks(self) -> Iterator[Chunk]:
        for path in sorted(self.root.rglob(self.pattern)):
            yield Chunk(
                chunk_id=path.relative_to(self.root).as_posix(),
                doc_id=path.stem,
                owner_id=None,
                text=path.read_text(encoding="utf-8"),
            )

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        for cid in chunk_ids:
            path = self._resolve(cid)
            path.unlink(missing_ok=True)

    def replace_chunks(self, chunks: Sequence[Chunk], embedder: Embedder | None = None) -> None:
        for c in chunks:
            self._resolve(c.chunk_id).write_text(c.text, encoding="utf-8")

    def write(self, documents: Iterable[tuple[str, str]]) -> None:
        """Write (doc_id, text) pairs as `<doc_id>.txt`. Used by the benchmark and tests."""
        self.root.mkdir(parents=True, exist_ok=True)
        for doc_id, text in documents:
            (self.root / f"{doc_id}.txt").write_text(text, encoding="utf-8")

    def _resolve(self, chunk_id: str) -> Path:
        # A chunk_id must stay inside the root, so a bad ID can never delete an unrelated file.
        path = (self.root / chunk_id).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError(f"{chunk_id!r} is outside {self.root}")
        return path
