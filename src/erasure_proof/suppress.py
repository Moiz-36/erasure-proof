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
          typos included. The list is a readable record of who asked to be erased, so it is
          never written to the list (T12): only the benchmark builds it, in memory. Plain
          entries in an older list are still read.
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
import warnings
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal, Protocol

from erasure_proof import erase, private
from erasure_proof.errors import ErasureProofError
from erasure_proof.find import Hit, hits_for, spread_by_document
from erasure_proof.find.content import (
    _WORD,
    LONGER_DOMAIN,
    NOT_AFTER_DECIMAL,
    NOT_BEFORE_DECIMAL,
    NUMBER_SEP,
    Match,
    find_in_record,
    find_in_text,
    readings,
)
from erasure_proof.find.metadata import owned_by
from erasure_proof.profile import (
    SIMILAR,
    STRENGTH,
    Kind,
    Profile,
    Variant,
    customer_id_key,
    email_key,
    iban_key,
    name_key,
    phone_key,
)
from erasure_proof.records import Chunk, payload_fields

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

# Words of one name may be separated by spaces, dots, commas or a hyphen ("M.-T. Renner"), or an
# apostrophe ("O'Brien" is two words here, in the tokens too).
_NAME_GAP = re.compile(r"[\s.,'-]+")
_MAX_NAME_WORDS = 5
EMAIL_SHAPE = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Any country (+44 …, 0044 …) or a national number, brackets allowed, as in content.py.
_PHONE = re.compile(
    r"(?<![\d+])(?:\+|\(?0)"
    # T22: no phone number has more than 15 digits. Without a limit, a long run of digits in an
    # upload became one candidate, tried at every length: work grew with its square.
    rf"(?:{NUMBER_SEP}\d){{1,24}}"
)
_IBAN = re.compile(
    rf"(?<![A-Z0-9])[A-Z]{{2}}{NUMBER_SEP}\d{NUMBER_SEP}\d(?:{NUMBER_SEP}[A-Z0-9]){{8,32}}",
    re.IGNORECASE,
)
# Everything a local part may hold (RFC 5322); 64 is its longest length, and keeps this linear.
_EMAIL = re.compile(r"[\w.!#$%&'*+/=?^`{|}~-]{1,64}@[\w-]+(?:\.[\w-]+){1,10}")
_LONGER_DOMAIN = re.compile(LONGER_DOMAIN, re.IGNORECASE)
_ID_PART = re.compile(r"[^\W_]+")
_ID_GAP = re.compile(r"[-_ ./]|[^\w\s]{1,3}")
_ID_END = re.compile(r"(?!\w|-\w)")
_ALL_DIGITS_ALONE = re.compile(rf"{NOT_AFTER_DECIMAL}\d+{NOT_BEFORE_DECIMAL}")
_MAX_ID_PARTS = 8


@lru_cache(maxsize=65536)
def token(key: bytes, kind: str, normalised: str) -> str:
    # Cached: screening checks the same candidate against every person on the list, and the
    # HMAC of one (key, kind, text) never changes.
    return hmac.new(key, f"{kind}\x00{normalised}".encode(), hashlib.sha256).hexdigest()


def name_words_key(text: str) -> str:
    """The key the gate compares names by: the name's words, folded, joined by one space."""
    return " ".join(name_key(w) for w in _WORD.findall(text))


def id_key(text: str) -> str:
    """The key the gate compares customer IDs by: "P-01", "P 01" and "P01" are one ID, as in Find.
    An ID of digits only keeps its separators, whichever they are ("2024/15" is "2024-15")."""
    key = customer_id_key(text)
    if any(ch.isalpha() for ch in key):
        return "".join(ch for ch in key if ch.isalnum())
    return re.sub(r"[-_ ./]", "-", key)


def tokens_for(profile: Profile, key: bytes) -> dict[str, list[str]]:
    """Every identifier of the profile as a keyed token, by kind. Nothing readable is kept."""
    out: dict[str, set[str]] = {}
    for v in profile.variants:
        if v.rule == SIMILAR:
            continue  # the gate sees the "_" itself
        normalised = name_words_key(v.text) if v.kind == "name" else v.key
        out.setdefault(v.kind, set()).add(token(key, v.kind, normalised))
        if v.kind == "customer_id":  # beside the plain key, which `owner` compares tags by
            out[v.kind].add(token(key, v.kind, id_key(v.text)))
    return {k: sorted(v) for k, v in out.items()}


def request_tokens(profile: Profile, key: bytes) -> list[str]:
    """The strong identifiers of one request, keyed, for the run journal (G3).

    A re-run may finish an earlier run only for the same person. Another label than the
    suppression list's tokens, so the two files can't be matched up without the key.
    """
    return sorted({token(key, f"request {v.kind}", v.key) for v in profile.strong_variants})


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
        found = []
        for group in _candidates(text):
            for kind, normalised, start, end in group:
                if self._has(kind, normalised):
                    surface = text[start:end]
                    similar = kind == "email" and not normalised.startswith("_")
                    rule = SIMILAR if similar and surface.startswith("_") else "suppressed"
                    found.append(Match(Variant(surface, kind, rule, ""), start, end, surface))
                    break
        found.sort(key=lambda m: (m.start, -(m.end - m.start)))
        out: list[Match] = []
        for m in found:  # longest match wins an overlap, as in find_in_text
            if not (out and m.start < out[-1].end):
                out.append(m)
        return out


# Candidates don't depend on who is on the list, so each text is scanned once, not once per
# person. A group holds alternatives for one place, best first (longest cut of a phone number).
Candidates = tuple[tuple[Kind, str, int, int], ...]


@lru_cache(maxsize=256)
def _candidates(text: str) -> tuple[Candidates, ...]:
    """Every group, from every reading of the text, with spans in the text as written."""
    groups = [
        tuple((kind, key, *r.to_original(start, end)) for kind, key, start, end in group)
        for r in readings(text)
        for group in (
            _number_candidates(r.text)
            if r.numbers_only
            else (*_name_candidates(r.text), *_strong_candidates(r.text))
        )
    ]
    return tuple(dict.fromkeys(groups))  # most readings of most texts agree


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


def _strong_candidates(text: str) -> tuple[Candidates, ...]:
    emails = [_email_candidates(text, m) for m in _EMAIL.finditer(text)]
    return tuple(emails + _number_candidates(text) + _id_candidates(text))


def _number_candidates(text: str) -> list[Candidates]:
    out = []
    # A phone or IBAN pattern can over-capture ("... 4412 33 is the IBAN"), so every cut is an
    # alternative, longest first; the first that is a known token wins.
    for pattern, kind, key_of in ((_PHONE, "phone", phone_key), (_IBAN, "iban", iban_key)):
        for m in _overlapping(pattern, text):
            raw = m.group()
            out.append(
                tuple(
                    (kind, key_of(raw[:cut]), m.start(), m.start() + cut)
                    for cut in range(len(raw), 5, -1)
                    # never a prefix of a longer number: no digit right after the cut, as in
                    # content.py's (?!\d)
                    if raw[cut - 1].isalnum()
                    and not text[m.start() + cut : m.start() + cut + 1].isdigit()
                )
            )
    return out


def _overlapping(pattern: re.Pattern[str], text: str) -> Iterator[re.Match[str]]:
    """Matches from every start: one number runs on into the next in a list of them."""
    m = pattern.search(text)
    while m:
        yield m
        m = pattern.search(text, m.start() + 1)


def _email_candidates(text: str, m: re.Match[str]) -> Candidates:
    """Every address Find could see here, longest first: a quote or "=" before it isn't part of
    it, and neither is a word after it ("…@example.net.Danke")."""
    at = text.index("@", m.start())
    starts = [i for i in range(m.start(), at) if i == 0 or not re.match(r"[\w.+-]", text[i - 1])]
    first_dot = text.index(".", at)
    ends = [
        i
        for i in range(m.end(), first_dot + 1, -1)
        if i == m.end() or text[i] == "_" or (text[i] == "." and not _LONGER_DOMAIN.match(text, i))
    ]
    found = [(email_key(text[a:b]), a, b) for a in starts for b in ends]
    # Without the "_" before it too: that is a similar address, for a person to decide on.
    found += [(key.lstrip("_"), a, b) for key, a, b in found if key.startswith("_")]
    return tuple(("email", *f) for f in found)


def _id_candidates(text: str) -> list[Candidates]:
    """Customer IDs, with or without separators, by the rules of content.py's pattern."""
    parts = list(_ID_PART.finditer(text))
    out = []
    for i, first in enumerate(parts):
        start = first.start()
        if start and (text[start - 1] in "-_"):
            continue
        group, spaced, plain = [], False, True
        for n in range(i, min(i + _MAX_ID_PARTS, len(parts))):
            end = parts[n].end()
            if n > i:
                gap = text[parts[n - 1].end() : parts[n].start()]
                if not _ID_GAP.fullmatch(gap):
                    break
                spaced |= gap not in "-_"
                plain &= gap in "-_ ./"
            surface = text[start:end]
            if not _ID_END.match(text, end):
                continue
            if surface.isdigit() and not _ALL_DIGITS_ALONE.fullmatch(text, start, end):
                continue
            if spaced and not any(ch.isdigit() for ch in surface):
                continue  # ordinary words
            keys = [customer_id_key(surface), *([id_key(surface)] if plain else [])]
            group += [("customer_id", k, start, end) for k in dict.fromkeys(keys)]
        if group:
            out.append(tuple(reversed(group)))
    return out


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
MIN_KEY_BYTES = 32  # G4: what the tool generates; an empty key makes every token guessable
# File modes mean nothing on Windows (os.stat says 0o666 for any writable file), so T5 is POSIX.
_POSIX = os.name == "posix"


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
            return self._long_enough({v.strip(): bytes.fromhex(k.strip()) for v, k in pairs})
        if not self.key_path.exists():
            return {}
        self._check_private()
        text = self.key_path.read_text(encoding="utf-8").strip()
        if not text.startswith("{"):  # a key file from before versions: one bare hex key
            return self._long_enough({"1": bytes.fromhex(text)})
        return self._long_enough({v: bytes.fromhex(k) for v, k in json.loads(text).items()})

    def _long_enough(self, keys: dict[str, bytes]) -> dict[str, bytes]:
        """G4: an empty or cut-off key file is refused, never used as a short key. Anyone holding
        a list made with one could test guesses against it."""
        for version, key in keys.items():
            if len(key) < MIN_KEY_BYTES:
                raise ErasureProofError(
                    f"suppression key version {version} is {len(key)} bytes; it must be at least "
                    f"{MIN_KEY_BYTES} bytes. Restore {self.key_path.name} (or {KEYS_ENV}) from "
                    "your backup; if nobody is on the list yet, delete the key file instead"
                )
        return keys

    def _check_private(self) -> None:
        """Raise RuntimeError if anyone but the owner can read the key file (FINDINGS T5).

        Key plus list lets anyone test "was this person erased?", so a key others can read is
        refused rather than used. Key files from v0.1.0 were written with the default mode
        (usually 0644) and need one `chmod 600` after the upgrade; the message says so.
        """
        if not _POSIX:
            return
        mode = os.stat(self.key_path).st_mode
        if mode & 0o077:
            raise ErasureProofError(
                f"the suppression key {self.key_path} can be read by other users "
                f"(mode {mode & 0o777:o}): run `chmod 600 {self.key_path}`, or keep the keys in "
                f"{KEYS_ENV}"
            )

    def _newest(self, create: bool) -> tuple[str, bytes] | None:
        keys = self.keys()
        if not keys:
            if not create:
                return None
            self.check_can_add()
            keys = self._write_new_key({})
        version = max(keys, key=int)
        return version, keys[version]

    def check_can_add(self) -> None:
        """Raise RuntimeError if a new entry would be added under a lost key (FINDINGS E15).

        Hashed entries with no key to match them mean the key file was deleted or not restored.
        Making a fresh key then would leave every earlier erasure unmatchable for good, so the
        user must restore the key first. Also checks every entry's key version is there.
        """
        if not self.keys() and any(e.mode == "hashed" for e in self.entries()):
            raise ErasureProofError(
                f"the suppression list {self.path} has entries but its key is missing "
                f"({self.key_path.name} or {KEYS_ENV}): restore it before erasing anyone else"
            )
        self.gates()  # raises if any entry's key version is missing

    def rotate_key(self) -> str:
        """Add a new key version for new entries; old versions stay for matching. Key file only."""
        if os.environ.get(KEYS_ENV):
            raise ErasureProofError(
                f"keys come from {KEYS_ENV}: add the new version in the secret store"
            )
        keys = self._write_new_key(self.keys())
        return max(keys, key=int)

    def _write_new_key(self, keys: dict[str, bytes]) -> dict[str, bytes]:
        if os.environ.get(KEYS_ENV):
            raise ErasureProofError(f"{KEYS_ENV} is set but empty")
        version = str(max(map(int, keys), default=0) + 1)
        new = {**keys, version: secrets.token_bytes(32)}
        text = json.dumps({v: k.hex() for v, k in new.items()}, indent=2)
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        if not keys:
            # The first key (FINDINGS E19): created only if no file exists, so two processes
            # making the first key at once can't overwrite each other. The loser uses the
            # winner's key instead of its own.
            try:
                fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                return self.keys()
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())  # G4: a power cut must not leave entries without their key
            return new
        # A rotation: written in full beside the old file, then swapped in.
        tmp = self.key_path.with_suffix(self.key_path.suffix + ".tmp")
        tmp.unlink(missing_ok=True)  # a leftover from a crash could have any mode
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # T5: private, like v1
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.key_path)
        return new

    def add(self, profile: Profile, mode: Mode = "hashed") -> Entry:
        added = datetime.now(UTC).date().isoformat()
        if mode != "hashed":
            # T12 (022, decided 2026-12-08): a list of erased people written in the clear is a
            # leak of exactly the people who asked to be forgotten. Plain entries already in a
            # list are still read, so they keep blocking; the benchmark's plain comparison
            # builds `ProfileGate`s in memory and never writes them.
            raise ValueError(
                f"mode {mode!r}: the suppression list only stores hashed entries; plain "
                "profiles are no longer written (FINDINGS T12)"
            )
        version, key = self._newest(create=True)
        tokens = tokens_for(profile, key)
        entry = Entry("hashed", added, tokens=tokens, gender=profile.gender, key_version=version)
        # Idempotent (F3): the entry is added before applying, so re-running a run that died
        # halfway is the normal recovery. The same person under the same key isn't added twice.
        same = (entry.mode, entry.tokens, entry.profile, entry.gender, entry.key_version)
        rows, cut = self._read()
        for _, old in rows:
            if (old.mode, old.tokens, old.profile, old.gender, old.key_version) == same:
                return old
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if cut is not None:  # F10: drop the cut-off line, so the new one isn't glued to it
            with self.path.open("r+b") as f:
                f.truncate(cut)
        # A19: a list edited by hand or copied may lack its last newline.
        before = self.path.read_bytes() if self.path.exists() else b""
        with open(self.path, "a", encoding="utf-8", opener=private.opener) as f:
            newline = "\n" if before and not before.endswith(b"\n") else ""
            f.write(newline + json.dumps(asdict(entry), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())  # F10: on disk before the first delete relies on it (F3)
        return entry

    def lift(self, profile: Profile) -> list[Entry]:
        """Remove the entries for this person, so their new documents can be indexed (E16).

        An entry is lifted if it shares at least one strong identifier (email, phone, IBAN,
        customer ID) with `profile`: the person comes back as a customer with the same email,
        and every block for them goes. A name alone is refused, because it could lift a
        namesake's block. Returns the lifted entries; with none, the file is left untouched.
        The caller holds the list's lock (as `erase` does) and writes the lift's report.
        """
        if not profile.strong_variants:
            raise ValueError(
                "lifting a suppression needs a strong identifier (email, phone, IBAN or "
                "customer ID): a name alone could lift a namesake's block"
            )
        if not self.path.exists():
            return []
        keys: dict[str, bytes] | None = None
        mine: dict[str, set[tuple[str, str]]] = {}  # key version -> (kind, token)
        given = {(v.kind, v.key) for v in profile.strong_variants}
        kept, lifted = [], []
        for line, e in self._read()[0]:  # a cut-off last line (F10) is dropped by the rewrite
            if e.mode == "plain":
                theirs = {(v.kind, v.key) for v in Profile(**e.profile).strong_variants}
                hit = bool(theirs & given)
            else:
                version = e.key_version or "1"
                if version not in mine:
                    keys = self.keys() if keys is None else keys
                    if version not in keys:
                        raise ErasureProofError(f"suppression key version {version} is missing")
                    mine[version] = {
                        (kind, t)
                        for kind, ts in tokens_for(profile, keys[version]).items()
                        if STRENGTH[kind] == "strong"
                        for t in ts
                    }
                theirs = {(kind, t) for kind, ts in e.tokens.items() for t in ts}
                hit = bool(theirs & mine[version])
            (lifted if hit else kept).append((e, line))
        if not lifted:
            return []
        # Atomic, like the source-file redaction (F1): the whole list is written beside the old
        # one, then swapped in. A crash halfway leaves the old list, never half of one.
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="", opener=private.opener) as f:
            f.writelines(line if line.endswith("\n") else line + "\n" for _, line in kept)
            f.flush()
            os.fsync(f.fileno())
        private.swap_in(tmp, self.path)
        return [e for e, _ in lifted]

    def _read(self) -> tuple[list[tuple[str, Entry]], int | None]:
        """(raw line, entry) for every entry, and where a cut-off last line starts, if any.

        F10: a crash halfway through an append leaves a last line with no newline that isn't
        valid JSON. Its `add` never returned, so that run never erased anyone (F3) and its
        re-run adds the person again: the line is skipped with a warning, and the next `add`
        removes it. Anything else that doesn't parse is damage and still raises.
        """
        if not self.path.exists():
            return [], None
        # Bytes, split on b"\n" only: offsets must be exact for the truncate, and on Windows
        # text-mode appends write "\r\n".
        raw_lines = self.path.read_bytes().split(b"\n")
        out, cut = [], None
        offset = 0
        for i, raw in enumerate(raw_lines):
            last = i == len(raw_lines) - 1  # after the final b"\n": no newline of its own
            start, offset = offset, offset + len(raw) + (0 if last else 1)
            line = raw.decode("utf-8")
            if not line.strip():
                continue
            try:
                out.append((line.rstrip("\r") + "\n", Entry(**json.loads(line))))
            except ValueError:
                if last:
                    warnings.warn(
                        f"{self.path}: the last line was cut off (a crash mid-append) and is "
                        "skipped; the next erasure removes it",
                        UserWarning,
                        stacklevel=3,
                    )
                    cut = start
                    break
                raise
        return out, cut

    def entries(self) -> list[Entry]:
        return [e for _, e in self._read()[0]]

    def gates(self) -> list[Gate]:
        out: list[Gate] = []
        keys: dict[str, bytes] | None = None
        for e in self.entries():
            if e.mode == "plain":
                # T19: anyone who can write this file could add one, for anyone, without the key;
                # `rescreen --apply` would then delete that person's records. A hashed entry
                # needs no signature: made without the key, its tokens match nobody.
                raise ErasureProofError(
                    f"{self.path} has a plain entry (added {e.added}). The tool doesn't write "
                    "those, and without a key nobody can tell who did. Check it against your "
                    "tickets, remove it with `lift-suppression`, and if it is genuine run "
                    "`erase` for that person again"
                )
            keys = self.keys() if keys is None else keys
            version = e.key_version or "1"
            if version not in keys:
                raise ErasureProofError(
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
    # Of `redacted`: those that tie name-only siblings to a person, so are to be written last.
    anchors: list[str] = field(default_factory=list)
    # How many records each erased person has here, in the list's order (T19).
    per_person: list[int] = field(default_factory=list)


def screen(
    chunks: Iterable[Chunk], gates: Sequence[Gate], *, merge_overlaps: bool = False
) -> Screened:
    """Apply Erase's rules (014) to incoming chunks, for every person on the list at once.

    Hits are spread by document per person (019), so a name-only paragraph of an upload whose
    header has the person's email is redacted, not just listed. Spreading is per gate: one
    person's email never raises another person's name.

    Spreading only sees this call's chunks. A body paragraph uploaded on its own, without the
    header that anchors it, is indexed unchanged and listed for review, the same as any name-only
    upload. Upload whole documents in one call to get the spread.

    Where two people's mentions overlap, the chunk is blocked. With `merge_overlaps`, everything
    they cover together is redacted instead.
    """
    chunks = list(chunks)
    out = Screened()
    hits_by_chunk: list[list] = [[] for _ in chunks]  # by position: an upload may repeat an ID
    # Text by text, not person by person: every person's gate reuses the text's candidates.
    per_gate = zip(
        *(
            [hits_for(LOCATION, c, g.owner(c), find_in_record(c, g.matches)) for g in gates]
            for c in chunks
        ),
        strict=True,
    )
    for g, per_chunk in zip(gates, per_gate, strict=bool(chunks)):
        flat = [h for hs in per_chunk for h in hs]
        spread = iter(spread_by_document(flat, gender=g.gender))
        out.per_person.append(0)
        for i, hs in enumerate(per_chunk):  # same order and length, so split it back up
            theirs = [next(spread) for _ in hs]
            hits_by_chunk[i] += theirs
            out.per_person[-1] += any(h.confidence == "high" for h in theirs)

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
            if merge_overlaps:
                new = erase.redact_record(chunk, _merged(chunk, high, step.hits))
            else:
                new = None if _overlap(high, step.hits) else erase.redact_record(chunk, high)
            if new is None:  # two people's spans overlap: don't guess, keep it out
                out.blocked.append(chunk.chunk_id)
            else:
                out.index.append(new)
                out.redacted.append(chunk.chunk_id)
                if erase.anchors_its_document(high):
                    out.anchors.append(chunk.chunk_id)
                if p.review or len(high) < len(step.hits):
                    out.review.append(chunk.chunk_id)
        else:  # delete: an erased person owns it
            out.blocked.append(chunk.chunk_id)
    return out


def _merged(chunk: Chunk, high: Sequence[Hit], every: Sequence[Hit]) -> list[Hit]:
    """`high`, each grown over whatever overlaps it, so no broken piece of a name is left."""
    values = {(): chunk.text, **dict(payload_fields(chunk))}
    out: list[Hit] = []
    for h in sorted(high, key=lambda h: h.span[0] - h.span[1]):  # longest first: it names the kind
        start, end = h.span
        if any(h.field == o.field and o.span[0] < end and start < o.span[1] for o in out):
            continue
        grown = True
        while grown:
            near = [
                o.span
                for o in every
                if o.field == h.field and o.span[0] < end and start < o.span[1]
            ]
            wider = (min(a for a, _ in near), max(b for _, b in near))
            grown, (start, end) = wider != (start, end), wider
        out.append(replace(h, span=(start, end), matched_text=values[h.field][start:end]))
    return out


def _overlap(high: Sequence[Hit], every: Sequence[Hit]) -> bool:
    """Does a span about to be redacted overlap a different span (another person's) at all?

    A partial redaction would leave a broken piece of the other name in the index.
    """
    spans = {(h.field, h.span) for h in every if h.span}
    return any(
        f == g and a != b and a[0] < b[1] and b[0] < a[1]
        for f, a in {(h.field, h.span) for h in high if h.span}
        for g, b in spans
    )


__all__ = ["HashedGate", "ProfileGate", "Screened", "SuppressionList", "screen"]
