"""Long documents split into chunks: does spreading by doc_id (019) close the gap?

The main dataset has one chunk per document (004), so "nearby" never leaves the chunk. Here
every planted person gets three long documents, four paragraphs each, split one chunk per
paragraph. Each paragraph is a different kind of chunk:

  header   full name + email           strong identifier, always high
  name     salutation only ("Mr. X")   review on its own, high once spread
  pronoun  "He was charged twice ..."  no identifier at all: Find can't see it
  neutral  order and shipping details  about the person only through the document

Documents:
  ticket      the person's own ticket, every chunk tagged with their customer ID
  raw-ticket  the same ticket uploaded without tags (a raw file, an email import)
  note        a meeting note that mentions the person (not theirs: redact, don't delete)
  family      the person's untagged ticket where one paragraph is about a relative, named only
              by the other-gender salutation ("Mrs. Hernandez" in Fred's ticket). That
              paragraph is nobody planted: it must stay, or at most go to review (008, 019).

Controls: a long ticket of each decoy (a namesake with their own email), and filler notes with
staff only. Neither may be touched.

Ground truth is per chunk, never the tool's Verify (006):
  identifiable  the chunk still exists and still contains how the person was written
  survives      the chunk still exists at all. For a pronoun chunk of the person's own
                ticket, that's the residue the tool can't reach without an owner tag.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass, field, replace

from benchmark.dataset import Dataset, Person
from benchmark.find_eval import request_profile
from benchmark.measure import probe_queries
from erasure_proof.embed import Embedder
from erasure_proof.find import find
from erasure_proof.ingest import index, to_chunks
from erasure_proof.pipeline import erase_person
from erasure_proof.stores.qdrant import QdrantStore

KINDS = ("header", "name", "pronoun", "neutral")
DOC_KINDS = ("ticket", "raw-ticket", "note", "family")

_TEXT = {
    "en": {
        "header": "From: {full} <{email}>\nSubject: invoice {order}",
        "ticket_name": "{sal} writes that invoice {order} lists the premium plan twice.",
        "note_header": "Meeting notes, support sync. Escalation from {full} ({email}).",
        "note_name": "{sal} had already called twice about invoice {order}.",
        "pronoun": "{He} was charged twice and wants the second payment refunded.",
        "neutral": "Order {order} shipped from the Leipzig warehouse on {day} March.",
        "filler": "Support sync. {staff} reviewed the backlog; release {day}.2 goes out Friday.",
        "relative": "{other} also called; the joint account is in both names.",
    },
    "de": {
        "header": "Von: {full} <{email}>\nBetreff: Rechnung {order}",
        "ticket_name": "{sal} schreibt, dass Rechnung {order} den Premium-Tarif doppelt enthält.",
        "note_header": "Protokoll Support-Runde. Eskalation von {full} ({email}).",
        "note_name": "{sal} hatte schon zweimal wegen Rechnung {order} angerufen.",
        "pronoun": "{He} wurde doppelt belastet und möchte die zweite Zahlung zurück.",
        "neutral": "Bestellung {order} ging am {day}. März aus dem Lager Leipzig raus.",
        "filler": "Support-Runde. {staff} hat den Rückstand geprüft; Release {day}.2 am Freitag.",
        "relative": "{other} hat auch angerufen; das Gemeinschaftskonto läuft auf beide Namen.",
    },
}
_HE = {("en", "f"): "She", ("en", "m"): "He", ("de", "f"): "Sie", ("de", "m"): "Er"}


@dataclass(frozen=True)
class LongChunk:
    """Ground truth for one chunk of a long document."""

    chunk_id: str
    doc_id: str
    person_id: str  # whose document or mention this is; staff filler: ""
    doc_kind: str  # ticket | raw-ticket | note | decoy | filler
    kind: str  # header | name | pronoun | neutral
    surfaces: tuple[str, ...]  # how the person is written in this chunk (empty: not at all)


def build(
    dataset: Dataset, seed: int = 11, fillers: int = 200
) -> tuple[list[dict], list[LongChunk]]:
    rng = random.Random(seed)
    docs: list[dict] = []
    truth: list[LongChunk] = []

    def add(doc_id: str, owner: str | None, lang: str, p: Person | None, doc_kind: str, paras):
        docs.append(
            {
                "doc_id": doc_id,
                "owner_id": owner,
                "lang": lang,
                "text": "\n\n".join(t for _, t, _ in paras),
            }
        )
        for i, (kind, _, surfaces) in enumerate(paras):
            pid = p.person_id if p else ""
            truth.append(LongChunk(f"{doc_id}#{i}", doc_id, pid, doc_kind, kind, tuple(surfaces)))

    def paragraphs(p: Person, note: bool) -> list[tuple[str, str, list[str]]]:
        t = _TEXT[p.lang]
        f = {
            "full": p.full,
            "email": p.email,
            "sal": p.salutation(p.lang),
            "He": _HE[(p.lang, p.gender)],
            "order": str(rng.randint(10000, 99999)),
            "day": str(rng.randint(1, 28)),
        }
        head = t["note_header" if note else "header"].format(**f)
        name = t["note_name" if note else "ticket_name"].format(**f)
        return [
            ("header", head, [p.full, p.email]),
            ("name", name, [f["sal"]]),
            ("pronoun", t["pronoun"].format(**f), []),
            ("neutral", t["neutral"].format(**f), []),
        ]

    for p in dataset.planted:
        n = p.person_id
        add(f"long-{n}-ticket", n, p.lang, p, "ticket", paragraphs(p, note=False))
        add(f"long-{n}-raw", None, p.lang, p, "raw-ticket", paragraphs(p, note=False))
        staff = rng.choice(dataset.staff).person_id
        add(f"long-{n}-note", staff, p.lang, p, "note", paragraphs(p, note=True))
        other = {"f": "m", "m": "f"}[p.gender]
        relative = Person(**{**asdict(p), "gender": other})  # same surname, other salutation
        family = paragraphs(p, note=False)[:2] + [
            ("relative", _TEXT[p.lang]["relative"].format(other=relative.salutation(p.lang)), [])
        ]
        add(f"long-{n}-family", None, p.lang, p, "family", family)
    for d in (p for p in dataset.people if p.is_decoy):
        add(
            f"long-{d.person_id}-ticket", d.person_id, d.lang, d, "decoy", paragraphs(d, note=False)
        )
    for i in range(fillers):
        s = rng.choice(dataset.staff)
        lang = rng.choice(("en", "de"))
        text = _TEXT[lang]["filler"].format(staff=s.full, day=rng.randint(1, 28))
        add(f"long-filler-{i:03d}", s.person_id, lang, None, "filler", [("neutral", text, [])])
    return docs, truth


@dataclass
class Row:
    strategy: str
    # (doc_kind, kind) -> [identifiable, survives, total]
    cells: dict[str, list[int]] = field(default_factory=dict)
    decoy_chunks_touched: int = 0
    relative_chunks_touched: int = 0  # other-gender salutation in the person's ticket
    filler_chunks_touched: int = 0
    review_left: int = 0
    raised_by_spread: int = 0
    queries: int = 0
    complete: int = 0  # requests Verify passed
    queries_leaking: int = 0  # probe queries returning a chunk that still identifies the person


def run(
    dataset: Dataset,
    store: QdrantStore,
    embedder: Embedder,
    spread: bool,
    gender: bool = True,
    k: int = 5,
) -> Row:
    """One row. `gender`: the request includes the person's gender, as from a CRM (008)."""
    docs, truth = build(dataset)
    chunks = to_chunks(docs, split="paragraph")
    original = {c.chunk_id: c.text for c in chunks}
    index(store, embedder, chunks)

    name = "tool, chunk only"
    if spread:
        name = "tool, spread by doc_id" + ("" if gender else ", no gender")
    row = Row(name)
    for p in dataset.planted:
        profile = request_profile(p)
        if not gender:
            profile = replace(profile, gender=None)
        if spread:
            row.raised_by_spread += len({h.chunk_id for h in find(profile, [store]) if h.spread})
        r = erase_person(profile, [store], store, embedder, spread=spread)
        row.complete += r.complete
        row.review_left += len({h.chunk_id for h in r.review})

    remaining = {c.chunk_id: c.text for c in store.iter_chunks()}
    cells: dict[str, Counter] = {}
    for t in truth:
        text = remaining.get(t.chunk_id)
        if t.kind == "relative":
            row.relative_chunks_touched += text != original[t.chunk_id]
            continue
        if t.doc_kind in ("decoy", "filler"):
            touched = text != original[t.chunk_id]
            if t.doc_kind == "decoy":
                row.decoy_chunks_touched += touched
            else:
                row.filler_chunks_touched += touched
            continue
        c = cells.setdefault(f"{t.doc_kind}/{t.kind}", Counter())
        c["total"] += 1
        c["survives"] += text is not None
        c["identifiable"] += text is not None and any(s in text for s in t.surfaces)
    row.cells = {key: [c["identifiable"], c["survives"], c["total"]] for key, c in cells.items()}

    by_id = {t.chunk_id: t for t in truth}
    for p in dataset.planted:
        for vector in embedder.embed(probe_queries(p)):
            row.queries += 1
            found = store.search(vector, k)
            row.queries_leaking += any(
                (t := by_id.get(c.chunk_id))
                and t.person_id == p.person_id
                and any(s in c.text for s in t.surfaces)
                for c, _ in found
            )
    return row
