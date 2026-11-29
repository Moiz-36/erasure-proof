"""Keep an erased person from coming back through re-ingestion (DECISIONS.md 018).

After an erasure, the same documents often arrive again: a nightly sync from the ticket system,
someone re-uploading an old export, a forwarded mail. A block-list of document hashes only stops
byte-identical copies. One added line or a changed footer, and the person is back.

So every document is screened *before* it is indexed, with the same rules Erase uses (014):

  block    the document is tagged with an erased person's customer ID: not indexed at all.
  redact   it holds a strong identifier of an erased person: the mentions become [NAME],
           [EMAIL], ... and the redacted text is indexed.
  review   only a name form matches. Could be a namesake (009), so it is indexed as it is and
           listed for a human.

What the gate matches against is the suppression list: one entry per erased person. Keeping it
is itself processing of personal data, so it holds as little as works. Two forms are built so
the benchmark can compare them:

  plain   the profile (name, emails, phones, IBANs, customer IDs) as given. Full Find matching,
          typos included. The list is a readable record of who asked to be erased.
  hashed  only keyed HMAC-SHA256 tokens of the normalised identifiers, with the key in a
          separate file. Nobody can read the list, or test a guess against it, without the key.
          Matching extracts candidates from the text (emails, phone numbers, IBANs, word runs)
          and hashes them, so typos can't be matched: a hash has no "one letter off".
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal, Protocol

from erasure_proof import erase
from erasure_proof.find import Hit, hits_for, spread_by_document
from erasure_proof.find.content import _WORD, Match, find_in_text
from erasure_proof.find.metadata import owned_by
from erasure_proof.profile import (
    Kind,
    Profile,
    Variant,
    customer_id_key,
    email_key,
    iban_key,
    name_key,
    phone_key,
)
from erasure_proof.records import Chunk

Mode = Literal["plain", "hashed"]
LOCATION = "ingest"  # Hits need a location; the gate sees chunks before any store does


class Gate(Protocol):
    """One erased person, as the gate sees them."""

    def owner(self, chunk: Chunk) -> str | None: ...

    def matches(self, text: str) -> list[Match]: ...

    @property
    def gender(self) -> str | None: ...


# ---- plain: the profile itself ------------------------------------------------------------


@dataclass
class ProfileGate:
    profile: Profile

    @property
    def gender(self) -> str | None:
        return self.profile.gender

    def owner(self, chunk: Chunk) -> str | None:
        return owned_by(chunk, self.profile)

    def matches(self, text: str) -> list[Match]:
        return find_in_text(text, self.profile)


# ---- hashed: keyed tokens only ------------------------------------------------------------

# Words of one name may be separated by spaces, dots, commas or a hyphen ("M.-T. Renner").
_NAME_GAP = re.compile(r"[\s.,-]+")
_MAX_NAME_WORDS = 5
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\d+])(?:\+49|0049|0)[ \t/().-]?\d(?:[ \t/().-]?\d)*")
_IBAN = re.compile(r"(?<![A-Z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]){8,32}", re.IGNORECASE)
_ID = re.compile(r"(?<![\w-])[\w-]+(?![\w-])")


@lru_cache(maxsize=65536)
def token(key: bytes, kind: str, normalised: str) -> str:
    # Cached: screening checks the same candidate against every person on the list, and the
    # HMAC of one (key, kind, text) never changes.
    return hmac.new(key, f"{kind}\x00{normalised}".encode(), hashlib.sha256).hexdigest()


def name_words_key(text: str) -> str:
    """The key the gate compares names by: the name's words, folded, joined by one space."""
    return " ".join(name_key(w) for w in _WORD.findall(text))


def tokens_for(profile: Profile, key: bytes) -> dict[str, list[str]]:
    """Every identifier of the profile as a keyed token, by kind. Nothing readable is kept."""
    out: dict[str, set[str]] = {}
    for v in profile.variants:
        normalised = name_words_key(v.text) if v.kind == "name" else v.key
        out.setdefault(v.kind, set()).add(token(key, v.kind, normalised))
    return {k: sorted(v) for k, v in out.items()}


@dataclass
class HashedGate:
    tokens: dict[str, set[str]]
    key: bytes
    gender: str | None = None  # kept in the clear: "f"/"m" alone identifies nobody (008)

    def _has(self, kind: str, normalised: str) -> bool:
        return token(self.key, kind, normalised) in self.tokens.get(kind, ())

    def owner(self, chunk: Chunk) -> str | None:
        if chunk.owner_id and self._has("customer_id", customer_id_key(chunk.owner_id)):
            return chunk.owner_id
        return None

    def matches(self, text: str) -> list[Match]:
        found = (self._names(text) if "name" in self.tokens else []) + self._strong(text)
        found.sort(key=lambda m: (m.start, -(m.end - m.start)))
        out: list[Match] = []
        for m in found:  # longest match wins an overlap, as in find_in_text
            if not (out and m.start < out[-1].end):
                out.append(m)
        return out

    def _match(self, kind: Kind, text: str, start: int, end: int) -> Match:
        surface = text[start:end]
        return Match(Variant(surface, kind, "suppressed", ""), start, end, surface)

    def _names(self, text: str) -> list[Match]:
        return self._pick(text, _name_candidates(text))

    def _strong(self, text: str) -> list[Match]:
        return self._pick(text, _strong_candidates(text))

    def _pick(self, text: str, groups: tuple[Candidates, ...]) -> list[Match]:
        """From each group of alternatives, the first one that is this person's token."""
        out = []
        for group in groups:
            for kind, normalised, start, end in group:
                if self._has(kind, normalised):
                    out.append(self._match(kind, text, start, end))
                    break
        return out


# Candidates don't depend on who is on the list, so each text is scanned once, not once per
# person. A group holds alternatives for one place, best first (longest cut of a phone number).
Candidates = tuple[tuple[Kind, str, int, int], ...]


@lru_cache(maxsize=256)
def _name_candidates(text: str) -> tuple[Candidates, ...]:
    words = list(_WORD.finditer(text))
    keys = [name_key(w.group()) for w in words]
    out = []
    for i in range(len(words)):
        for n in range(2, _MAX_NAME_WORDS + 1):
            if i + n > len(words):
                break
            gap = text[words[i + n - 2].end() : words[i + n - 1].start()]
            if not _NAME_GAP.fullmatch(gap):
                break  # a longer window would cross the same gap
            start, end = words[i].start(), words[i + n - 1].end()
            if (start and text[start - 1] in "@+_") or text[end : end + 1] == "@":
                continue  # part of an email address, as in content.py
            out.append((("name", " ".join(keys[i : i + n]), start, end),))
    return tuple(out)


@lru_cache(maxsize=256)
def _strong_candidates(text: str) -> tuple[Candidates, ...]:
    out = [(("email", email_key(m.group()), m.start(), m.end()),) for m in _EMAIL.finditer(text)]
    # A phone or IBAN pattern can over-capture ("... 4412 33 is the IBAN"), so every cut is an
    # alternative, longest first; the first that is a known token wins.
    for pattern, kind, key_of in ((_PHONE, "phone", phone_key), (_IBAN, "iban", iban_key)):
        for m in pattern.finditer(text):
            raw = m.group()
            out.append(
                tuple(
                    (kind, key_of(raw[:cut]), m.start(), m.start() + cut)
                    for cut in range(len(raw), 5, -1)
                    # never a prefix of a longer number: no digit right after the cut, as in
                    # content.py's (?!\d)
                    if raw[cut - 1].isalnum() and not raw[cut : cut + 1].isdigit()
                )
            )
    out += [
        (("customer_id", customer_id_key(m.group()), m.start(), m.end()),)
        for m in _ID.finditer(text)
    ]
    return tuple(out)


# ---- the list -----------------------------------------------------------------------------


@dataclass
class Entry:
    mode: Mode
    added: str
    profile: dict | None = None  # plain
    tokens: dict[str, list[str]] = field(default_factory=dict)  # hashed
    gender: str | None = None  # hashed mode: lets the gate spread like Find (019)
    # Which key made the tokens (hashed mode). None: an entry from before key versions, made
    # with version "1".
    key_version: str | None = None


KEYS_ENV = "ERASURE_PROOF_SUPPRESSION_KEYS"


class SuppressionList:
    """A JSONL file of erased people, plus (hashed mode) a versioned key ring.

    This list is pseudonymous personal data: it exists only so an erasure stays honoured, and
    holds the minimum needed for that (keyed tokens, an optional "f"/"m"). DECISIONS.md 018.

    Keys (018.3, decided 2026-11-29): the company's secret store, read at runtime, separate from
    the report's content-hash key (005). Set `ERASURE_PROOF_SUPPRESSION_KEYS` to
    "1:<hex>,2:<hex>". Without it, a key file next to the list is used (the local default).

    Rotation is not the usual kind. A rotated key would mean re-hashing every entry, and the
    identifiers are gone: that was the point. So every entry records its `key_version`, old
    versions are kept for matching, and new entries use the newest. A lost old key means its
    entries can't be matched any more; the README says so.
    """

    def __init__(self, path: Path, key_path: Path | None = None) -> None:
        self.path = Path(path)
        self.key_path = Path(key_path) if key_path else self.path.with_suffix(".key")

    def keys(self) -> dict[str, bytes]:
        """Every key version, from the environment or else the key file. Empty if none yet."""
        raw = os.environ.get(KEYS_ENV)
        if raw:
            pairs = (item.split(":", 1) for item in raw.split(",") if item.strip())
            return {v.strip(): bytes.fromhex(k.strip()) for v, k in pairs}
        if not self.key_path.exists():
            return {}
        text = self.key_path.read_text(encoding="utf-8").strip()
        if not text.startswith("{"):  # a key file from before versions: one bare hex key
            return {"1": bytes.fromhex(text)}
        return {v: bytes.fromhex(k) for v, k in json.loads(text).items()}

    def _newest(self, create: bool) -> tuple[str, bytes] | None:
        keys = self.keys()
        if not keys:
            if not create:
                return None
            keys = self._write_new_key({})
        version = max(keys, key=int)
        return version, keys[version]

    def rotate_key(self) -> str:
        """Add a new key version for new entries; old versions stay for matching. Key file only."""
        if os.environ.get(KEYS_ENV):
            raise RuntimeError(
                f"keys come from {KEYS_ENV}: add the new version in the secret store"
            )
        keys = self._write_new_key(self.keys())
        return max(keys, key=int)

    def _write_new_key(self, keys: dict[str, bytes]) -> dict[str, bytes]:
        if os.environ.get(KEYS_ENV):
            raise RuntimeError(f"{KEYS_ENV} is set but empty")
        version = str(max(map(int, keys), default=0) + 1)
        keys = {**keys, version: secrets.token_bytes(32)}
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        self.key_path.write_text(
            json.dumps({v: k.hex() for v, k in keys.items()}, indent=2), encoding="utf-8"
        )
        return keys

    def add(self, profile: Profile, mode: Mode = "hashed") -> Entry:
        added = datetime.now(UTC).date().isoformat()
        if mode == "plain":
            fields = (
                "first_name",
                "last_name",
                "emails",
                "phones",
                "ibans",
                "customer_ids",
                "gender",
            )
            entry = Entry("plain", added, profile={f: getattr(profile, f) for f in fields})
        else:
            version, key = self._newest(create=True)
            tokens = tokens_for(profile, key)
            entry = Entry(
                "hashed", added, tokens=tokens, gender=profile.gender, key_version=version
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        return entry

    def entries(self) -> list[Entry]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [Entry(**json.loads(line)) for line in f if line.strip()]

    def gates(self) -> list[Gate]:
        out: list[Gate] = []
        keys: dict[str, bytes] | None = None
        for e in self.entries():
            if e.mode == "plain":
                out.append(ProfileGate(Profile(**e.profile)))
                continue
            keys = self.keys() if keys is None else keys
            version = e.key_version or "1"
            if version not in keys:
                raise RuntimeError(
                    f"suppression key version {version} is missing: its entries can't be checked"
                )
            out.append(
                HashedGate({k: set(v) for k, v in e.tokens.items()}, keys[version], e.gender)
            )
        return out

    def __len__(self) -> int:
        return len(self.entries())


# ---- screening ----------------------------------------------------------------------------


@dataclass
class Screened:
    """What the gate did to one batch. Chunk IDs only: no text, safe to log."""

    index: list[Chunk] = field(default_factory=list)  # to index, some of them redacted
    blocked: list[str] = field(default_factory=list)
    redacted: list[str] = field(default_factory=list)
    review: list[str] = field(default_factory=list)  # indexed unchanged, for a human to check


def screen(chunks: Iterable[Chunk], gates: Sequence[Gate]) -> Screened:
    """Apply Erase's rules (014) to incoming chunks, for every person on the list at once.

    Hits are spread by document per person (019), so a name-only paragraph of an upload whose
    header has the person's email is redacted, not just listed. Spreading is per gate: one
    person's email never raises another person's name.

    Spreading only sees this call's chunks. A body paragraph uploaded on its own, without the
    header that anchors it, is indexed unchanged and listed for review, the same as any name-only
    upload. Upload whole documents in one call to get the spread.
    """
    chunks = list(chunks)
    hits_by_chunk: list[list] = [[] for _ in chunks]  # by position: an upload may repeat an ID
    for g in gates:
        per_chunk = [hits_for(LOCATION, c, g.owner(c), g.matches(c.text)) for c in chunks]
        flat = [h for hs in per_chunk for h in hs]
        spread = iter(spread_by_document(flat, gender=g.gender))
        for i, hs in enumerate(per_chunk):  # same order and length, so split it back up
            hits_by_chunk[i] += [next(spread) for _ in hs]

    out = Screened()
    for chunk, hits in zip(chunks, hits_by_chunk, strict=True):
        if not hits:
            out.index.append(chunk)
            continue
        p = erase.plan(hits)
        step = p.steps[0] if p.steps else None  # one record, so at most one step
        if step is None:
            out.index.append(chunk)
            out.review.append(chunk.chunk_id)
        elif step.action == "redact":
            # Only the high hits: another person's name-only mention in the same chunk is
            # theirs to review, not to be redacted because someone else's email is nearby.
            high = [h for h in step.hits if h.confidence == "high"]
            text = None if _overlap(high, step.hits) else erase.redact(chunk.text, high)
            if text is None:  # two people's spans overlap: don't guess, keep it out
                out.blocked.append(chunk.chunk_id)
            else:
                out.index.append(
                    Chunk(chunk.chunk_id, chunk.doc_id, chunk.owner_id, text, chunk.metadata)
                )
                out.redacted.append(chunk.chunk_id)
                if len(high) < len(step.hits):
                    out.review.append(chunk.chunk_id)
        else:  # delete: an erased person owns it
            out.blocked.append(chunk.chunk_id)
    return out


def _overlap(high: Sequence[Hit], every: Sequence[Hit]) -> bool:
    """Does a span about to be redacted overlap a different span (another person's) at all?

    A partial redaction would leave a broken piece of the other name in the index.
    """
    spans = {h.span for h in every if h.span}
    return any(
        a != b and a[0] < b[1] and b[0] < a[1]
        for a in {h.span for h in high if h.span}
        for b in spans
    )


__all__ = ["HashedGate", "ProfileGate", "Screened", "SuppressionList", "screen"]
