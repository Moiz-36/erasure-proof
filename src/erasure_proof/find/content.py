"""Content match: find the person's variants inside chunk text.

Rule-based, and run on every chunk. Each variant becomes a regular expression that tolerates the
spelling differences the profile's keys already ignore:

  names   case-insensitive; any run of spaces, dots and commas between tokens
          ("F. Hernandez", "F.Hernandez", "f  hernandez")
  email   case-insensitive, must not be part of a longer address
  phone   +49 / 0049 / 0 prefix, then the digits with optional spaces, slashes, dashes
  IBAN    the characters with an optional space, dot, comma, dash or line break between them

We search for the person's known identifiers rather than extracting every email or phone from
the text and comparing. That way a regex that over-captures (an IBAN followed by an upper-case
word) can't make a real mention look like a different string.

Typos get a second, fuzzy pass over names only (DECISIONS.md 011): a run of words
matches a name variant when every word is exact except one, and that one is within
FUZZY_MAX_EDITS edits (Damerau/OSA: a swap of two neighbouring letters counts as one) and at
least FUZZY_MIN_LEN letters long. "Mark Wtason" matches "Mark Watson"; "Mark Wilson" does not.
Fuzzy hits are name hits, so they are weak and follow the same confidence rule (009).
Emails, phones and IBANs are never fuzzy-matched: a near-miss there is a different person.

The entity recogniser (spaCy or Presidio) is not used yet. It comes after the comparison in
DECISIONS.md, open question "spaCy or Presidio".
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import cache
from itertools import pairwise

from rapidfuzz.distance import OSA

from erasure_proof import number_words
from erasure_proof.profile import (
    DEFAULT_COUNTRY,
    FOLD,
    SIMILAR,
    Profile,
    Variant,
    email_key,
    fold,
    iban_key,
    name_key,
    split_phone,
)
from erasure_proof.records import Chunk, Path, payload_fields

FUZZY_MAX_EDITS = 1
FUZZY_MIN_LEN = 5

# A word: letters, optionally joined by hyphens ("Hans-Rainer"). Digits and "_" are not letters.
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
# What may sit between the words of one name: the same separators the exact pattern allows.
_GAP = re.compile(r"[\s.,]+")


@dataclass(frozen=True)
class Match:
    variant: Variant
    start: int
    end: int
    text: str
    field: Path = ()  # the payload field it is in (G9); () is the chunk's text


def find_in_record(chunk: Chunk, matches: Callable[[str], Iterable[Match]]) -> list[Match]:
    """`matches` run over the chunk's text and over every payload field (G9).

    A loader often stores an author or a customer's email beside the text. That is as much the
    person's data as the text is, and Qdrant returns it with every search.
    """
    out = list(matches(chunk.text))
    for path, value in payload_fields(chunk):
        out += [replace(m, field=path) for m in matches(value)]
    return out


def find_in_text(text: str, profile: Profile, fuzzy: bool = True) -> list[Match]:
    """Every non-overlapping mention of the person in `text`. Longest match wins an overlap.

    Exact matches always beat fuzzy ones at the same place, so a fuzzy hit only fills a gap.

    Matching runs on normalised copies (NFC, no zero-width characters; attack report #3):
    "Müller" stored as u + combining diaeresis (macOS, PDF extracts) and an email with a
    zero-width space pasted into it are found. Spans and text refer to the original, so
    Erase redacts the right characters, the invisible ones included.
    """
    copies = readings(text)
    found = [
        r.match(v, m.start(), m.end())
        for r in copies
        for v in profile.variants
        if not r.numbers_only or v.kind in ("phone", "iban")
        for m in _pattern(v).finditer(r.text)
        if not (v.rule == SIMILAR and email_key(m.group()) in profile.not_emails)
    ]
    if fuzzy:
        exact = list(found)
        for r in copies:
            if r.numbers_only:
                continue
            for f in _fuzzy_names(r.text, profile):
                m = r.match(f.variant, f.start, f.end)
                if not any(m.start < e.end and e.start < m.end for e in exact):
                    found.append(m)

    # Several variants can hit the same place ("Mr. Jones" and "Mr Jones" both match "Mr. Jones";
    # "+49 151 2215279" and "0151 2215279" both match a phone). Keep the longest, then the first.
    found.sort(key=lambda m: (m.start, -(m.end - m.start)))
    out: list[Match] = []
    for m in found:
        if out and m.start < out[-1].end:
            continue
        out.append(m)
    return out


@dataclass(frozen=True)
class Reading:
    """One matching form of a text, and where each of its characters came from."""

    text: str
    original: str
    starts: list[int]  # empty: position for position the same as the original
    ends: list[int]
    numbers_only: bool = False  # number words became digits: only phones and IBANs count here

    def to_original(self, start: int, end: int) -> tuple[int, int]:
        """The same span in the original string."""
        # Invisible characters inside a match (a zero-width space in an email) fall between its
        # first and last character, so the original span covers them and Erase removes them too.
        return (self.starts[start], self.ends[end - 1]) if self.starts else (start, end)

    def match(self, variant: Variant, start: int, end: int) -> Match:
        """A match at this span of the reading, as one in the original."""
        start, end = self.to_original(start, end)
        return Match(variant, start, end, self.original[start:end])


def readings(text: str) -> list[Reading]:
    """Every way this text can be read. A match in any of them counts (A1).

    The same characters can mean two things, and nothing in the text says which. "=DE" is one
    quoted-printable byte, or the start of the IBAN in "IBAN=DE67…". "\\n" is a line break in
    JSON, or part of the path "C:\\new". A dash joins "Hans–Rainer", or cuts a sentence—like
    this. Picking one reading would hide whatever is only visible in the other.

    An HTML code has one meaning, so every reading decodes it: "a&#46;fred@…" is "a.fred@…",
    another person's address, and never "fred@…" after a semicolon.
    """
    escapes = [_ENTITY]
    if _ESCAPE.search(text):
        escapes = [_ESCAPE, _ENTITY]
        if _QUOTED_PRINTABLE.search(text):  # "email=FA%40…" is a URL, not quoted-printable
            escapes.insert(1, _ESCAPE_BUT_QP)
    out: dict[str, Reading] = {}
    for escape in escapes:
        for wall in (False, True):
            r = _read(text, escape, wall)
            out.setdefault(r.text, r)
    spoken = [s for r in out.values() if (s := _spoken(r))]
    return [*out.values(), *{s.text: s for s in spoken}.values()]


def _spoken(r: Reading) -> Reading | None:
    """The reading with its number words as digits (026), or None if it has none."""
    words = number_words.spans(r.text)
    if not words:
        return None
    text, starts, ends, pos = "", [], [], 0
    for start, end, digits in [*words, (len(r.text), len(r.text), "")]:
        text += r.text[pos:start] + digits
        for i in range(pos, start):
            a, b = r.to_original(i, i + 1)
            starts.append(a)
            ends.append(b)
        if digits:
            a, b = r.to_original(start, end)
            starts += [a] * len(digits)
            ends += [b] * len(digits)
        pos = end
    return Reading(text, r.original, starts, ends, numbers_only=True)


def _read(text: str, escape: re.Pattern[str], wall: bool) -> Reading:
    """One reading. `escape`: which escapes to decode. `wall`: a dash separates words.

    Matching form is `profile.fold`: NFKC, apostrophe and dash variants unified, invisible
    characters dropped (FINDINGS E4-E6), the same fold the profile's input gets.

    Escapes are decoded as one unit each (FINDINGS E12-E14): JSON "\\u00fc" or "\\n", HTML
    "&uuml;" or "&#64;", URL "%40", and quoted-printable "=C3=BC" or a soft line break "=\\r\\n".
    Every character a unit decodes to maps back to the whole unit, so a redaction removes the
    escape itself.

    Done per unit (an escape, or a base character with the combining marks after it), so every
    normalised character knows which original characters it came from.
    """
    clean = text.isascii() or (
        unicodedata.is_normalized("NFKC", text) and not any(ord(ch) in FOLD for ch in text)
    )
    if clean and not escape.search(text):
        return Reading(_LOOSE_HYPHEN.sub(_WALL, text) if wall else text, text, [], [])
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    i = 0
    while i < len(text):
        m = escape.match(text, i)
        if m:
            j, piece = m.end(), _decode(m)
        else:
            j = i + 1
            while j < len(text) and unicodedata.combining(text[j]):
                j += 1
            piece = text[i:j]
        piece = fold(piece.translate(_LONG_DASHES) if wall else piece)
        out.append(piece)
        starts += [i] * len(piece)
        ends += [j] * len(piece)
        i = j
    norm = "".join(out)
    return Reading(_LOOSE_HYPHEN.sub(_WALL, norm) if wall else norm, text, starts, ends)


# What a dash becomes when it separates words: no pattern accepts it inside an identifier, and
# none refuses an identifier next to it.
_WALL = "|"
_LONG_DASHES = dict.fromkeys(map(ord, "‒–—−"), _WALL)
# A hyphen used as a dash: doubled, or with a word on one side only ("-fred@…" in a list).
_LOOSE_HYPHEN = re.compile(r"-(?=-)|(?<=-)-|(?<![\w.+])-(?=\w)|(?<=\w)-(?!\w)")

# One escape unit. Quoted-printable is a run of "=XX" (UTF-8 bytes of one or more characters)
# or a soft line break; upper-case hex only, as the standard writes it, so "x=40" in ordinary
# prose stays rare. HTML named entities must end in ";" ("R&D" is not one). Any number of
# backslashes: JSON stored inside JSON doubles them.
_QP = r"|(?P<soft>=\r?\n)|(?P<qp>(?:=[0-9A-F]{2})+)"
_HTML = (
    r"&#(?P<dec>\d{1,7});|&#[xX](?P<hex>[0-9a-fA-F]{1,6});|&(?P<name>[A-Za-z][A-Za-z0-9]{1,31});"
)
_BUT_QP = (
    r"\\+u(?P<u>[0-9a-fA-F]{4})|\\+(?P<short>[nrtbf\"/])|(?P<url>(?:%[0-9a-fA-F]{2})+)|" + _HTML
)
_QUOTED_PRINTABLE = re.compile(_QP[1:])
_ESCAPE = re.compile(_BUT_QP + _QP)
_ESCAPE_BUT_QP = re.compile(_BUT_QP)
_ENTITY = re.compile(_HTML)
_SHORT = {"n": "\n", "r": "\r", "t": "\t", "b": " ", "f": " "}


def _decode(m: re.Match[str]) -> str:
    """What one escape unit stands for; the unit itself if it isn't a real escape."""
    unit = m.groupdict()
    if unit.get("soft"):
        return ""
    if encoded := unit.get("qp") or unit.get("url"):
        raw = bytes.fromhex(re.sub("[=%]", "", encoded))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("latin-1")
    if short := unit.get("short"):
        return _SHORT.get(short, short)
    if unit.get("u"):
        return chr(int(unit["u"], 16))
    if unit["dec"] or unit["hex"]:
        code = int(unit["dec"]) if unit["dec"] else int(unit["hex"], 16)
        return chr(code) if code <= 0x10FFFF else m.group()
    return html.unescape(m.group())  # an unknown name ("&foo;") comes back unchanged


# What may stand between the characters of a phone number or IBAN (026): up to five signs of any
# kind, so that "0151 -- 221" and "DE67 | 3562" match, and one line break: a PDF cuts a number
# wherever the line ends. Every character still has to fit. A "+" starts another number.
_SIGN = r"(?:[^\w\r\n+]|_)"
NUMBER_SEP = rf"{_SIGN}{{0,5}}(?:\r?\n{_SIGN}{{0,3}})?"


# After an email: more of its domain, so it is another address ("fred@example.net.br", A8). Only
# what ends like a domain counts. ".Danke" (no space after a full stop) or ".txt" doesn't: missing
# this person's address there would be worse than an odd-looking redaction.
LONGER_DOMAIN = (
    r"(?!\.(?-i:[A-Z][a-z]))(?:\.[\w-]+)*"
    r"\.(?:[a-z]{2}|com|net|org|info|biz|edu|gov|mil|int)(?![^\W_]|-)"
)
# Around an ID that is only digits: the rest of an amount ("1234,56", "0.1234"; A9).
NOT_AFTER_DECIMAL = r"(?<!\d\.)"
NOT_BEFORE_DECIMAL = r"(?![.,]\d{1,2}(?!\d))"


def as_read(surface: str, variant_rule: str, profile: Profile) -> str:
    """How a match reads once its escapes are decoded ("&#95;george@…" is "_george@…")."""
    for r in readings(surface):
        for v in profile.variants:
            if v.rule == variant_rule and _pattern(v).fullmatch(r.text):
                return r.text
    return surface


@cache
def _pattern(v: Variant) -> re.Pattern[str]:
    if v.kind == "name":
        tokens = [t for t in re.split(r"[\s.,]+", v.text) if t]
        # A name must not be glued to other letters ("Jonesy"), and must not be the local part
        # of an email ("fred.hernandez@...": dots are allowed between name tokens, so without
        # the "@" guard the namesake's address would match as a name). No trailing dot is
        # captured, so redacting "Mr. Jones." keeps the sentence's full stop.
        body = r"[\s.,]+".join(re.escape(t) for t in tokens)
        return re.compile(rf"(?<![\w.@+-]){body}(?![\w@-])", re.IGNORECASE)
    if v.kind == "email":
        # A domain can't hold "_", so one after it ends the address ("…@example.net_backup").
        end = rf"(?![^\W_]|-|{LONGER_DOMAIN})"
        text = re.escape(v.text)
        if v.rule == SIMILAR:
            text = f"_*{text}"
        return re.compile(rf"(?<![\w.+-]){text}{end}", re.IGNORECASE)
    if v.kind == "phone":
        cc, nsn = split_phone(v.text)
        sep = NUMBER_SEP
        body = sep.join(nsn)
        # International: +CC or 00CC, then an optional trunk zero written "(0)".
        prefix = rf"(?:\+|0{sep}0){sep}{sep.join(cc)}{sep}(?:\(0\){sep})?"
        if cc == DEFAULT_COUNTRY:  # a national number in a German company is a German one
            prefix = rf"(?:{prefix}|\(?0{sep})"
        return re.compile(rf"(?<![\d+]){prefix}{body}(?!\d)")
    if v.kind == "iban":
        body = NUMBER_SEP.join(iban_key(v.text))
        return re.compile(rf"(?<![A-Z0-9]){body}(?![0-9])", re.IGNORECASE)
    # customer_id: one optional separator between characters (FINDINGS E8), so "P01" also
    # matches "P-01", "P 01" and "p.01", but never part of a longer ID ("P-012", "P010").
    # Only digits: a separator only where the ID has one, or "1234" matches "12.34 EUR" (A9).
    digits = not any(ch.isalpha() for ch in v.text)
    body = ""
    for given, ch in re.findall(r"([\W_]*)([^\W_])", v.text):
        if body and given:
            body += rf"(?:[-_ ./]?|{re.escape(given)})"
        elif body and not digits:
            body += "[-_ ./]?"
        body += re.escape(ch)
    before, after = (NOT_AFTER_DECIMAL, NOT_BEFORE_DECIMAL) if digits else ("", "")
    return re.compile(rf"(?<![\w-]){before}{body}(?![\w]|-\w){after}", re.IGNORECASE)


def _fuzzy_names(text: str, profile: Profile) -> list[Match]:
    """Name variants written with one small typo in one word (see module docstring)."""
    words = [(w.start(), w.end(), name_key(w.group())) for w in _WORD.finditer(text)]
    targets: dict[tuple[str, ...], Variant] = {}
    for v in profile.weak_variants:
        toks = tuple(v.key.split())
        # One-word variants can't be fuzzy: that would be a fuzzy surname on its own (008).
        if len(toks) >= 2:
            targets.setdefault(toks, v)

    out: list[Match] = []
    for toks, v in targets.items():
        n = len(toks)
        for i in range(len(words) - n + 1):
            window = words[i : i + n]
            # The words must be one name: only spaces, dots or commas between them.
            if any(not _GAP.fullmatch(text[a[1] : b[0]]) for a, b in pairwise(window)):
                continue
            if not _one_typo([w[2] for w in window], toks):
                continue
            start, end = window[0][0], window[-1][1]
            # Same guards as the exact pattern: not inside an email or a longer token.
            if (start > 0 and text[start - 1] in "@.+-_") or (end < len(text) and text[end] in "@"):
                continue
            surface = text[start:end]
            fv = Variant(text=surface, kind="name", rule=f"{v.rule}+fuzzy", key=name_key(surface))
            out.append(Match(fv, start, end, surface))
    return out


def _one_typo(words: list[str], target: tuple[str, ...]) -> bool:
    diffs = [(w, t) for w, t in zip(words, target, strict=True) if w != t]
    if len(diffs) != 1:
        return False
    w, t = diffs[0]
    if min(len(w), len(t)) < FUZZY_MIN_LEN:
        return False
    return OSA.distance(w, t, score_cutoff=FUZZY_MAX_EDITS) <= FUZZY_MAX_EDITS
