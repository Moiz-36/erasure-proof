"""Numbers written in words, German and English: "null eins fünf eins" is 0151 (026).

Only phones and IBANs are compared with the result. Elsewhere a number word is ordinary text:
"a ten percent discount" is not customer A10, and one@example.net is not 1@example.net.
"""

from __future__ import annotations

import re
from functools import lru_cache

_ONES = {
    "null zero oh o": "0",
    "eins one": "1",
    "zwei zwo two": "2",
    "drei three": "3",
    "vier four": "4",
    "fünf five": "5",
    "sechs six": "6",
    "sieben seven": "7",
    "acht eight": "8",
    "neun nine": "9",
}
_TEENS = {
    "zehn ten": "10",
    "elf eleven": "11",
    "zwölf twelve": "12",
    "dreizehn thirteen": "13",
    "vierzehn fourteen": "14",
    "fünfzehn fifteen": "15",
    "sechzehn sixteen": "16",
    "siebzehn seventeen": "17",
    "achtzehn eighteen": "18",
    "neunzehn nineteen": "19",
}
_TENS = {
    "zwanzig twenty": "2",
    "dreißig thirty": "3",
    "vierzig forty": "4",
    "fünfzig fifty": "5",
    "sechzig sixty": "6",
    "siebzig seventy": "7",
    "achtzig eighty": "8",
    "neunzig ninety": "9",
}
MIN_DIGITS = 6  # fewer in the whole text can't be a phone or an IBAN


def _words() -> dict[str, str]:
    ones = {w: d for ws, d in _ONES.items() for w in ws.split()}
    tens = {w: d for ws, d in _TENS.items() for w in ws.split()}
    out = {"plus": "+"} | ones | {w: d for ws, d in _TEENS.items() for w in ws.split()}
    for ten, t in tens.items():
        out[ten] = f"{t}0"
        for one, d in ones.items():
            if d != "0":
                out |= {f"{ten}{gap}{one}": t + d for gap in ("", " ", "-")}  # fifty-one
                out[f"{one.removesuffix('s') if d == '1' else one}und{ten}"] = t + d
    for prefix, times in (("double ", 2), ("triple ", 3)):
        out |= {prefix + one: d * times for one, d in ones.items()}
    for umlaut, others in (("ü", ("ue", "u")), ("ö", ("oe", "o")), ("ß", ("ss",))):
        out |= {w.replace(umlaut, o): d for w, d in out.items() if umlaut in w for o in others}
    return out


_WORDS = _words()
_WORD = re.compile("|".join(sorted(_WORDS, key=len, reverse=True)), re.IGNORECASE)
# Whole words only, but German may write several as one ("nulleins"), also next to digits.
_NUMBER = re.compile(rf"(?<![^\W_])(?=\d*[a-z])(?:\d|{_WORD.pattern})++(?![^\W_])", re.IGNORECASE)


_TOKEN = re.compile(r"[^\W_]+")


@lru_cache(maxsize=50_000)
def _is_number(token: str) -> bool:
    return not token.isdigit() and _NUMBER.fullmatch(token) is not None


def spans(text: str) -> list[tuple[int, int, str]]:
    """Every number word in `text` as (start, end, digits); none if no number can come of it."""
    # Most texts have no number word. Asking per distinct word is much faster than the pattern.
    if not any(map(_is_number, set(_TOKEN.findall(text)))):
        return []
    found = [
        (w.start(), w.end(), _WORDS[w.group().lower()])
        for n in _NUMBER.finditer(text)
        for w in _WORD.finditer(text, n.start(), n.end())
    ]
    digits = sum(ch.isdigit() for ch in text) + sum(len(d) for *_, d in found)
    return found if digits >= MIN_DIGITS else []


def to_digits(text: str) -> str:
    """`text` with every number word as digits."""
    out, pos = "", 0
    for start, end, digits in spans(text):
        out += text[pos:start] + digits
        pos = end
    return out + text[pos:]
