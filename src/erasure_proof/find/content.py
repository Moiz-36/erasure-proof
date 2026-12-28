"""Content match: find the person's variants inside chunk text.

Rule-based, and run on every chunk. Each variant becomes a regular expression that tolerates the
spelling differences the profile's keys already ignore:

  names   case-insensitive; any run of spaces, dots and commas between tokens
          ("F. Hernandez", "F.Hernandez", "f  hernandez")
  email   case-insensitive, must not be part of a longer address
  phone   +49 / 0049 / 0 prefix, then the digits with optional spaces, slashes, dashes
  IBAN    the characters with optional single spaces ("DE67 3562 ...")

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

from erasure_proof.profile import (
    DEFAULT_COUNTRY,
    FOLD,
    Profile,
    Variant,
    fold,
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

    Matching runs on a normalised copy (NFC, no zero-width characters; attack report #3):
    "Müller" stored as u + combining diaeresis (macOS, PDF extracts) and an email with a
    zero-width space pasted into it are found. Spans and text refer to the original, so
    Erase redacts the right characters, the invisible ones included.
    """
    norm, starts, ends = normalise(text)
    found: list[Match] = []
    for v in profile.variants:
        for m in _pattern(v).finditer(norm):
            found.append(Match(v, m.start(), m.end(), m.group()))
    if fuzzy:
        exact = list(found)
        for m in _fuzzy_names(norm, profile):
            if not any(m.start < e.end and e.start < m.end for e in exact):
                found.append(m)
    if norm is not text:
        found = [to_original(m, text, starts, ends) for m in found]

    # Several variants can hit the same place ("Mr. Jones" and "Mr Jones" both match "Mr. Jones";
    # "+49 151 2215279" and "0151 2215279" both match a phone). Keep the longest, then the first.
    found.sort(key=lambda m: (m.start, -(m.end - m.start)))
    out: list[Match] = []
    for m in found:
        if out and m.start < out[-1].end:
            continue
        out.append(m)
    return out


def normalise(text: str) -> tuple[str, list[int], list[int]]:
    """(the text in matching form, original start and end of each of its characters).

    Matching form is `profile.fold`: NFKC, apostrophe and dash variants unified, invisible
    characters dropped (FINDINGS E4-E6), the same fold the profile's input gets.

    Escapes are decoded as one unit each (FINDINGS E12-E14): JSON "\\u00fc", HTML "&uuml;" or
    "&#64;", and quoted-printable "=C3=BC" or a soft line break "=\\r\\n". Every character a
    unit decodes to maps back to the whole unit, so a redaction removes the escape itself.

    Done per unit (an escape, or a base character with the combining marks after it), so every
    normalised character knows which original characters it came from. Text that is already
    clean is returned as the same object, and the maps are empty.
    """
    if not _ESCAPE.search(text) and (
        text.isascii()
        or (unicodedata.is_normalized("NFKC", text) and not any(ord(ch) in FOLD for ch in text))
    ):
        return text, [], []
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    i = 0
    while i < len(text):
        m = _ESCAPE.match(text, i)
        if m:
            j, piece = m.end(), fold(_decode(m))
        else:
            j = i + 1
            while j < len(text) and unicodedata.combining(text[j]):
                j += 1
            piece = fold(text[i:j])
        out.append(piece)
        starts += [i] * len(piece)
        ends += [j] * len(piece)
        i = j
    return "".join(out), starts, ends


# One escape unit. Quoted-printable is a run of "=XX" (UTF-8 bytes of one or more characters)
# or a soft line break; upper-case hex only, as the standard writes it, so "x=40" in ordinary
# prose stays rare. HTML named entities must end in ";" ("R&D" is not one).
_ESCAPE = re.compile(
    r"\\u(?P<u>[0-9a-fA-F]{4})"
    r"|&#(?P<dec>\d{1,7});|&#[xX](?P<hex>[0-9a-fA-F]{1,6});|&(?P<name>[A-Za-z][A-Za-z0-9]{1,31});"
    r"|(?P<soft>=\r?\n)|(?P<qp>(?:=[0-9A-F]{2})+)"
)


def _decode(m: re.Match[str]) -> str:
    """What one escape unit stands for; the unit itself if it isn't a real escape."""
    if m["soft"]:
        return ""
    if m["qp"]:
        raw = bytes.fromhex(m["qp"].replace("=", ""))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("latin-1")
    if m["u"]:
        return chr(int(m["u"], 16))
    if m["dec"] or m["hex"]:
        code = int(m["dec"]) if m["dec"] else int(m["hex"], 16)
        return chr(code) if code <= 0x10FFFF else m.group()
    decoded = html.unescape(m.group())
    return decoded  # an unknown name ("&foo;") comes back unchanged


def to_original(m: Match, original: str, starts: list[int], ends: list[int]) -> Match:
    """The same match, with its span and text in the original string."""
    # Invisible characters inside the match (a zero-width space in an email) fall between its
    # first and last character, so the original span covers them and Erase removes them too.
    start, end = starts[m.start], ends[m.end - 1]
    return Match(m.variant, start, end, original[start:end])


# Separators allowed between the digits of a phone number: up to three of space, tab, slash,
# dot, dash and brackets, so "(0151) 2215279", "+49 (151) 221 52 79" and "0151/221-5279" match.
_PHONE_SEP = r"[ \t/().-]{0,3}"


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
        return re.compile(rf"(?<![\w.+-]){re.escape(v.text)}(?![\w-])", re.IGNORECASE)
    if v.kind == "phone":
        cc, nsn = split_phone(v.text)
        sep = _PHONE_SEP
        body = sep.join(nsn)
        # International: +CC or 00CC, then an optional trunk zero written "(0)".
        prefix = rf"(?:\+|00){cc}{sep}(?:\(0\){sep})?"
        if cc == DEFAULT_COUNTRY:  # a national number in a German company is a German one
            prefix = rf"(?:{prefix}|\(?0{sep})"
        return re.compile(rf"(?<![\d+]){prefix}{body}(?!\d)")
    if v.kind == "iban":
        body = " ?".join(re.escape(ch) for ch in re.sub(r"\s", "", v.text))
        return re.compile(rf"(?<![A-Z0-9]){body}(?![0-9])", re.IGNORECASE)
    # customer_id: one optional separator between characters (FINDINGS E8), so "P01" also
    # matches "P-01", "P 01" and "p.01", but never part of a longer ID ("P-012", "P010").
    body = "[-_ ./]?".join(re.escape(ch) for ch in v.text if ch.isalnum())
    return re.compile(rf"(?<![\w-]){body}(?![\w]|-\w)", re.IGNORECASE)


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
    diffs = [(w, t) for w, t in zip(words, target) if w != t]
    if len(diffs) != 1:
        return False
    w, t = diffs[0]
    if min(len(w), len(t)) < FUZZY_MIN_LEN:
        return False
    return OSA.distance(w, t, score_cutoff=FUZZY_MAX_EDITS) <= FUZZY_MAX_EDITS
