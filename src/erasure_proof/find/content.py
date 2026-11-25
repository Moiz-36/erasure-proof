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

Typos get a second, fuzzy pass over names only (DECISIONS.md 011, proposed): a run of words
matches a name variant when every word is exact except one, and that one is within
FUZZY_MAX_EDITS edits (Damerau/OSA: a swap of two neighbouring letters counts as one) and at
least FUZZY_MIN_LEN letters long. "Mark Wtason" matches "Mark Watson"; "Mark Wilson" does not.
Fuzzy hits are name hits, so they are weak and follow the same confidence rule (009).
Emails, phones and IBANs are never fuzzy-matched: a near-miss there is a different person.

The entity recogniser (spaCy or Presidio) is not used yet. It comes after the comparison in
DECISIONS.md, open question "spaCy or Presidio".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from itertools import pairwise

from rapidfuzz.distance import OSA

from erasure_proof.profile import Profile, Variant, name_key, phone_key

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


def find_in_text(text: str, profile: Profile, fuzzy: bool = True) -> list[Match]:
    """Every non-overlapping mention of the person in `text`. Longest match wins an overlap.

    Exact matches always beat fuzzy ones at the same place, so a fuzzy hit only fills a gap.
    """
    found: list[Match] = []
    for v in profile.variants:
        for m in _pattern(v).finditer(text):
            found.append(Match(v, m.start(), m.end(), m.group()))
    if fuzzy:
        exact = list(found)
        for m in _fuzzy_names(text, profile):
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
        digits = phone_key(v.text)
        sep = r"[ \t/().-]?"
        body = sep.join(digits)
        return re.compile(rf"(?<![\d+])(?:\+49|0049|0){sep}{body}(?!\d)")
    if v.kind == "iban":
        body = " ?".join(re.escape(ch) for ch in re.sub(r"\s", "", v.text))
        return re.compile(rf"(?<![A-Z0-9]){body}(?![0-9])", re.IGNORECASE)
    # customer_id
    return re.compile(rf"(?<!\w){re.escape(v.text)}(?!\w)", re.IGNORECASE)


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
