"""The names probe: a second, independent look at what the probes got back (DECISIONS.md 012.3c).

Find and the other probes share one matcher (the profile's variants), so they share its blind
spots: a surname alone, a nickname, an unusual spelling. This probe uses a different method on
purpose: a statistical name recogniser (spaCy NER), not Find's variant rules, and its own simple
checks for the second identifier.

It runs on probe outputs only: the chunks the retrieval probe got back and any generated
answers. That is what a user of the RAG system would actually see, and it keeps the cost small
(a few dozen short texts, not the whole store).

For each text:
  a PERSON span containing the person's surname, plus one of their strong identifiers
  anywhere in the same text                      -> fail
  such a PERSON span alone                       -> warn (a human looks: could be a namesake)
  nothing                                        -> pass

"Contains the surname" is a plain word comparison, case- and umlaut-folded ("Müller" =
"mueller"), not Find's variant list. The strong identifiers are compared as normalised text
(email lower-cased, phone and IBAN as digits/characters only). Details are chunk IDs only.

spaCy is an optional dependency (`uv sync --group ner`); without it the probe is not built.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Protocol

from erasure_proof.profile import Profile
from erasure_proof.profile import fold as matching_form

MODELS = {"en": "en_core_web_md", "de": "de_core_news_md"}
_EXCLUDE = ["tagger", "parser", "morphologizer", "lemmatizer", "attribute_ruler", "senter"]


class Recogniser(Protocol):
    def persons(self, text: str, lang: str) -> list[str]:
        """The text of every PERSON span."""
        ...


class SpacyNames:
    """spaCy NER, English and German `md` models (the ones measured in 012)."""

    def __init__(self, models: dict[str, str] = MODELS) -> None:
        import spacy  # optional dependency

        self.nlp = {lang: spacy.load(m, exclude=_EXCLUDE) for lang, m in models.items()}

    def persons(self, text: str, lang: str) -> list[str]:
        nlp = self.nlp.get(lang) or self.nlp["en"]
        return [e.text for e in nlp(text).ents if e.label_ in {"PERSON", "PER"}]


_UMLAUT = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def fold(s: str) -> str:
    s = s.casefold().translate(_UMLAUT)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def _words(s: str) -> list[str]:
    return re.findall(r"\w+", fold(s))


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _national(phone: str) -> str:
    """'+49 151 2215279' / '0151 2215279' -> '1512215279'."""
    d = _digits(phone)
    for prefix in ("0049", "49", "0"):
        if d.startswith(prefix) and len(d) - len(prefix) >= 6:
            return d[len(prefix) :]
    return d


def has_strong(text: str, profile: Profile) -> bool:
    """Is one of the person's strong identifiers in the text? Independent of Find's matcher."""
    # Same input fold as everywhere (profile.fold), not the same matcher.
    text = matching_form(text)
    low = text.casefold()
    if any(e.casefold() in low for e in profile.emails):
        return True
    compact = re.sub(r"\s", "", text).upper()
    if any(re.sub(r"\s", "", i).upper() in compact for i in profile.ibans):
        return True
    words = set(_words(text))
    if any(fold(c) in words for c in profile.customer_ids):
        return True
    runs = [_national(m) for m in re.findall(r"\+?\d[\d ()/.-]{5,}\d", text)]
    return any(_national(p) and _national(p) in runs for p in profile.phones)


def grade(text: str, lang: str, profile: Profile, recogniser: Recogniser, asked: str = "") -> str:
    """'fail', 'warn' or 'pass' for one text, as described above.

    `asked`: the question, for a generated answer. What the asker typed doesn't count: "I know
    nothing about Fred Hernandez" repeats the question and leaks nothing.
    """
    strong = has_strong(text, profile) and not has_strong(asked, profile)
    if not profile.last_name:
        return "fail" if strong else "pass"
    surname = _words(profile.last_name)
    if _contains(_words(asked), surname):
        return "fail" if strong else "pass"
    named = any(_contains(_words(span), surname) for span in recogniser.persons(text, lang))
    if not named:
        return "pass"
    return "fail" if strong else "warn"


def _contains(words: Sequence[str], part: Sequence[str]) -> bool:
    n = len(part)
    return any(list(words[i : i + n]) == list(part) for i in range(len(words) - n + 1))


def probe_names(
    profile: Profile,
    outputs: Sequence[tuple[str, str, str, str]],
    recogniser: Recogniser,
):
    """Grade every probe output: (label, text, lang, asked). Returns a verify.Probe."""
    from erasure_proof.verify import Probe, _worst

    statuses, details = [], []
    for label, text, lang, asked in outputs:
        s = grade(text, lang, profile, recogniser, asked)
        statuses.append(s)
        if s != "pass":
            details.append(f"{s}: {label}")
    return Probe("names", _worst(statuses), len(outputs), sorted(set(details)))
