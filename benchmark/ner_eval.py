"""spaCy vs Presidio: how well does each one tag the planted names as a person?

The open question in DECISIONS.md: should Find use an entity recogniser for names, and which
one? An NER model can't tell *which* person a name belongs to, so it would not replace the
profile match. It could do two things: catch name forms the profile doesn't generate ("Cabrera"
alone, a nickname), and act as a cross-check in Verify. This measures the part we can score.

For every planted name mention (ground truth, never the tool's own output, 006) we ask:
  found   a PERSON span overlaps the mention
  exact   a PERSON span covers the whole mention
and split by language and by how the name is written. Spans that overlap no known name
(planted people, namesakes, staff) are counted as "other": mostly false positives, some are
names the generator put in by accident. A sample is kept so a person can check.

Both tools get the same spaCy models (en_core_web_md, de_core_news_md), so the comparison is
about what Presidio adds on top of spaCy, not about model size.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

from benchmark.dataset import Dataset

MODELS = {"en": "en_core_web_md", "de": "de_core_news_md"}
Span = tuple[int, int]


class Recogniser(Protocol):
    name: str

    def persons(self, text: str, lang: str) -> list[Span]: ...


class SpacyNER:
    name = "spacy"

    def __init__(self, models: dict[str, str] = MODELS) -> None:
        import spacy

        # Only NER is needed. Loading without the parser, tagger etc. is faster, and it is what
        # Find would do. Presidio loads the full pipeline, which is part of what we compare.
        self.nlp = {
            lang: spacy.load(
                m,
                exclude=[
                    "tagger",
                    "parser",
                    "morphologizer",
                    "lemmatizer",
                    "attribute_ruler",
                    "senter",
                ],
            )
            for lang, m in models.items()
        }

    def persons(self, text: str, lang: str) -> list[Span]:
        doc = self.nlp[lang](text)
        return [(e.start_char, e.end_char) for e in doc.ents if e.label_ in {"PERSON", "PER"}]


class PresidioNER:
    name = "presidio"

    def __init__(self, models: dict[str, str] = MODELS) -> None:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        conf = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": k, "model_name": v} for k, v in models.items()],
        }
        engine = NlpEngineProvider(nlp_configuration=conf).create_engine()
        self.analyzer = AnalyzerEngine(nlp_engine=engine, supported_languages=list(models))

    def persons(self, text: str, lang: str) -> list[Span]:
        res = self.analyzer.analyze(text, language=lang, entities=["PERSON"])
        return [(r.start, r.end) for r in res]


@dataclass
class Mention:
    doc_id: str
    lang: str
    form: str
    role: str
    span: Span
    text: str


@dataclass
class NerResult:
    tool: str
    seconds: float
    docs: int
    found: Counter = field(default_factory=Counter)  # key: (lang, form)
    exact: Counter = field(default_factory=Counter)
    total: Counter = field(default_factory=Counter)
    other_spans: int = 0
    all_spans: int = 0
    other_sample: list[str] = field(default_factory=list)
    missed_sample: list[str] = field(default_factory=list)

    def rate(self, counter: Counter, lang: str | None = None, form: str | None = None):
        keys = [k for k in self.total if (lang in (None, k[0])) and (form in (None, k[1]))]
        n = sum(self.total[k] for k in keys)
        return sum(counter[k] for k in keys), n

    def to_dict(self) -> dict:
        def table(c: Counter) -> dict:
            return {f"{lang}/{form}": c[(lang, form)] for lang, form in sorted(self.total)}

        return {
            "tool": self.tool,
            "seconds": round(self.seconds, 1),
            "docs": self.docs,
            "total": table(self.total),
            "found": table(self.found),
            "exact": table(self.exact),
            "all_spans": self.all_spans,
            "other_spans": self.other_spans,
            "other_sample": self.other_sample,
            "missed_sample": self.missed_sample,
        }


def _is_name(surface: str) -> bool:
    return "@" not in surface and not re.search(r"\d", surface)


def _occurrences(text: str, needle: str) -> list[Span]:
    return [(m.start(), m.end()) for m in re.finditer(re.escape(needle), text)]


def planted_mentions(dataset: Dataset) -> list[Mention]:
    docs = {d.doc_id: d for d in dataset.documents}
    out: list[Mention] = []
    for a in dataset.appearances:
        doc = docs[a.doc_id]
        for s in {s for s in a.surfaces if _is_name(s)}:
            for span in _occurrences(doc.text, s):
                out.append(Mention(a.doc_id, doc.lang, a.form, a.role, span, s))
    return out


def _known_name_spans(dataset: Dataset, mentions: list[Mention]) -> dict[str, list[Span]]:
    """Every place a known person's name is written: planted mentions plus staff names."""
    known: dict[str, list[Span]] = {}
    for m in mentions:
        known.setdefault(m.doc_id, []).append(m.span)
    staff_names = set()
    for s in dataset.staff:
        staff_names |= {f"{s.first} {s.last}", s.last, s.first}
    for d in dataset.documents:
        for n in staff_names:
            known.setdefault(d.doc_id, []).extend(_occurrences(d.text, n))
    return known


def _overlaps(a: Span, b: Span) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def evaluate_ner(dataset: Dataset, rec: Recogniser, sample: int = 25) -> NerResult:
    mentions = planted_mentions(dataset)
    by_doc: dict[str, list[Mention]] = {}
    for m in mentions:
        by_doc.setdefault(m.doc_id, []).append(m)
    known = _known_name_spans(dataset, mentions)

    spans: dict[str, list[Span]] = {}
    t0 = time.perf_counter()
    for d in dataset.documents:
        spans[d.doc_id] = rec.persons(d.text, d.lang)
    result = NerResult(rec.name, time.perf_counter() - t0, len(dataset.documents))

    texts = {d.doc_id: d.text for d in dataset.documents}
    for doc_id, found in spans.items():
        result.all_spans += len(found)
        for sp in found:
            if not any(_overlaps(sp, k) for k in known.get(doc_id, [])):
                result.other_spans += 1
                if len(result.other_sample) < sample:
                    result.other_sample.append(f"{doc_id}: {texts[doc_id][sp[0] : sp[1]]}")
        for m in by_doc.get(doc_id, []):
            key = (m.lang, m.form)
            result.total[key] += 1
            if any(_overlaps(sp, m.span) for sp in found):
                result.found[key] += 1
            else:
                if len(result.missed_sample) < sample:
                    result.missed_sample.append(f"{doc_id} [{m.lang}/{m.form}]: {m.text}")
            if any(sp[0] <= m.span[0] and sp[1] >= m.span[1] for sp in found):
                result.exact[key] += 1
    return result
