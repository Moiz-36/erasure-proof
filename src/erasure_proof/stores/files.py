"""Source files: the original documents a RAG system was built from.

Deleting a person's chunks from the vector database does nothing if the raw upload is still on
disk: the next re-index brings them straight back. So the source folder is a store like any
other, and Find scans it.

One file is one record. `chunk_id` is the path relative to the root ("tickets/doc-0001.txt"),
`doc_id` is the same path without its extension ("tickets/doc-0001"), so a file and the
chunks indexed from it share a doc_id when ingestion uses the same convention, and two files
with the same name in different folders never do. Raw files carry no owner tag, so only the
content match can find a person here.

What is read, and what isn't (attack report 2026-12-08, #5, #7, #8):
  - Every common text format, not only *.txt: a .md or .csv holds an email just as well.
  - UTF-8, UTF-16 and UTF-32 with their byte order mark, else Latin-1 (older German files). A
    file is written back in the encoding it was read in, so a redaction changes only the
    redacted spans.
  - Symlinks are never followed: the target may be outside the folder, and erasing there is
    not this store's call.
  - Anything not read is listed in `unscanned` with the reason. The pipeline turns that into a
    report gap and an incomplete run: a file nobody looked at can't be called clean.
"""

from __future__ import annotations

import codecs
import os
import re
import shutil
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from erasure_proof.embed import Embedder
from erasure_proof.records import Chunk

# FINDINGS T14: bigger text files are listed as not scanned, for a person to check. Exported
# mailboxes and logs can be gigabytes; reading one whole would stall the run (and memory).
MAX_FILE_BYTES = 20 * 1024 * 1024

TEXT_SUFFIXES = frozenset(
    {
        ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl",
        ".html", ".htm", ".xml", ".eml", ".log", ".yaml", ".yml",
    }
)  # fmt: skip


class SourceFileStore:
    # One file is one document, so two files sharing a doc_id (t1.txt, t1.csv) are a clash (T20).
    one_record_per_document = True

    def __init__(self, root: Path, suffixes: Iterable[str] = TEXT_SUFFIXES) -> None:
        self.root = Path(root)
        self.suffixes = frozenset(s.lower() for s in suffixes)
        self._encoding: dict[str, str] = {}  # chunk_id -> encoding it was read in
        self.unscanned: dict[str, str] = {}  # relative path -> why it was not read

    @property
    def location(self) -> str:
        return f"files:{self.root.as_posix()}"

    def iter_chunks(self) -> Iterator[Chunk]:
        self.unscanned = {}
        for path in self._walk():
            rel = path.relative_to(self.root).as_posix()
            if path.is_symlink():
                self.unscanned[rel] = "symlink, not followed"
                continue
            if path.suffix.lower() not in self.suffixes:
                self.unscanned[rel] = "not a text format this store reads"
                continue
            try:
                size = path.stat().st_size
            except OSError as e:
                self.unscanned[rel] = f"could not be read: {e.strerror}"
                continue
            if size > MAX_FILE_BYTES:
                self.unscanned[rel] = (
                    f"larger than {MAX_FILE_BYTES // (1024 * 1024)} MB ({size} bytes): "
                    "split it, or check it by hand"
                )
                continue
            try:
                text, encoding = _read(path)
            except OSError as e:  # G7: listed, so the rest is still erased
                self.unscanned[rel] = f"could not be read: {e.strerror}"
                continue
            self._encoding[rel] = encoding
            if "\0" in text:
                # A2: UTF-16 with no mark, or cut off, reads as Latin-1 with a NUL in every pair,
                # and no pattern matches through that.
                self.unscanned[rel] = "unknown text encoding (perhaps UTF-16): save it as UTF-8"
            if path.suffix.lower() == ".eml" and _BASE64_PART.search(text):
                # FINDINGS E14: a base64 body can't be matched or redacted in place. The
                # headers are still scanned below; the file is listed so a person decodes it.
                self.unscanned[rel] = "base64-encoded email part: decode it and check by hand"
            yield Chunk(
                chunk_id=rel,
                doc_id=path.relative_to(self.root).with_suffix("").as_posix(),
                owner_id=None,
                text=text,
            )

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        for cid in chunk_ids:
            self._resolve(cid).unlink(missing_ok=True)

    def replace_chunks(self, chunks: Sequence[Chunk], embedder: Embedder | None = None) -> None:
        for c in chunks:
            encoding = self._encoding.get(c.chunk_id, "utf-8")
            path = self._resolve(c.chunk_id)
            # FINDINGS F1: never open the original with "w", which empties it before writing.
            # Write a temporary file beside it and swap it in, so a crash or a full disk
            # leaves the company's original document as it was.
            tmp = path.with_name(f".{path.name}.erasure-tmp")
            try:
                with tmp.open("w", encoding=encoding, newline="") as f:
                    f.write(c.text)
                    f.flush()
                    os.fsync(f.fileno())
                # B8: the new file would get the default mode (umask), so a 0640 document
                # could become readable by everyone. Copy the original's mode across. (Owner
                # and group stay the process's: changing them needs root.)
                shutil.copymode(path, tmp)
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)

    def write(self, documents: Iterable[tuple[str, str]]) -> None:
        """Write (doc_id, text) pairs as `<doc_id>.txt`. Used by the benchmark and tests."""
        self.root.mkdir(parents=True, exist_ok=True)
        for doc_id, text in documents:
            (self.root / f"{doc_id}.txt").write_text(text, encoding="utf-8")

    def _walk(self) -> Iterator[Path]:
        """Every file and symlink under the root, sorted, without entering symlinked folders."""
        found: list[Path] = []

        def unreadable(e: OSError) -> None:
            # G7: os.walk skips a folder it can't open without a word; nobody looked inside.
            rel = Path(e.filename).relative_to(self.root).as_posix()
            self.unscanned[rel] = f"folder could not be read: {e.strerror}"

        for folder, dirs, files in os.walk(self.root, onerror=unreadable, followlinks=False):
            base = Path(folder)
            for d in list(dirs):
                if (base / d).is_symlink():
                    dirs.remove(d)
                    found.append(base / d)  # listed as unscanned, never entered
            found += [base / f for f in files]
        return iter(sorted(found))

    def _resolve(self, chunk_id: str) -> Path:
        # A chunk_id must stay inside the root, so a bad ID can never delete an unrelated file.
        path = (self.root / chunk_id).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError(f"{chunk_id!r} is outside {self.root}")
        return path


# A2: Notepad's and Excel's "Unicode". The mark says which one, so nothing is guessed. UTF-32
# first: its little-endian mark starts with UTF-16's.
_MARKS = {
    codecs.BOM_UTF32_LE: "utf-32-le",
    codecs.BOM_UTF32_BE: "utf-32-be",
    codecs.BOM_UTF16_LE: "utf-16-le",
    codecs.BOM_UTF16_BE: "utf-16-be",
}

_BASE64_PART = re.compile(r"(?im)^content-transfer-encoding:\s*base64\s*$")


def _read(path: Path) -> tuple[str, str]:
    # Decoded from bytes: CRLF/LF stay exactly as on disk, so a redaction changes only the
    # redacted spans and the spans line up with the file. So does the byte order mark.
    # B3: cp1252 before latin-1. Windows-1252 is what "not UTF-8" usually means for documents
    # (Word, Outlook, Excel exports). Read as latin-1, its ’ € „ (0x80-0x9F) become control
    # characters, and the apostrophe folding (E4) can't see them. cp1252 leaves five bytes
    # undefined; a file holding one falls through to latin-1, which decodes any byte. Either
    # way the file is written back in the encoding it was read in, so bytes round-trip.
    data = path.read_bytes()
    marked = [encoding for mark, encoding in _MARKS.items() if data.startswith(mark)]
    for encoding in (*marked, "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise AssertionError("unreachable: latin-1 decodes every byte")
