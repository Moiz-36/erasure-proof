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

The entity recogniser (spaCy or Presidio) is not used yet. It comes after the comparison in
DECISIONS.md, open question "spaCy or Presidio".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

from erasure_proof.profile import Profile, Variant, phone_key


@dataclass(frozen=True)
class Match:
    variant: Variant
    start: int
    end: int
    text: str


def find_in_text(text: str, profile: Profile) -> list[Match]:
    """Every non-overlapping mention of the person in `text`. Longest match wins an overlap."""
    found: list[Match] = []
    for v in profile.variants:
        for m in _pattern(v).finditer(text):
            found.append(Match(v, m.start(), m.end(), m.group()))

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
