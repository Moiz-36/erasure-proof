"""Erase: turn Find's hits into actions, then carry them out.

One action per record (DECISIONS.md 014, proposed), decided in this order:

  skip        every hit in the record is "review". Nothing happens; it goes on the review
              list. Erase never acts on a name alone (009) unless a human approved that record
              (`approved`), and then it is treated like a high record below.
  invalidate  the record is in a lossless store (the semantic cache, 013.1). Dropped; the
              source data still exists, so the next question is answered fresh.
  delete      the person is the record's subject: its document is tagged with their customer
              ID in any store (owner tag), so the source file and every chunk of that document
              go too. Also used when a hit has no span to redact (a derived hit).
  redact      the record only mentions the person: each matched span is replaced by a
              placeholder ("[NAME]", "[EMAIL]", ...), the vector is re-embedded and the record
              is overwritten. The rest of the document stays useful.

`plan()` is pure: it only looks at hits, so a dry run shows exactly what `apply()` would do.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from erasure_proof.embed import Embedder
from erasure_proof.find.hits import Hit
from erasure_proof.stores.base import Store

Action = Literal["delete", "redact", "invalidate"]

PLACEHOLDER = {
    "name": "[NAME]",
    "email": "[EMAIL]",
    "phone": "[PHONE]",
    "iban": "[IBAN]",
    "customer_id": "[ID]",
}


@dataclass(frozen=True)
class Step:
    """What happens to one record. Holds hits only to know the spans; no text of its own."""

    location: str
    chunk_id: str
    doc_id: str
    action: Action
    reason: str
    hits: tuple[Hit, ...]


@dataclass
class Plan:
    steps: list[Step] = field(default_factory=list)
    review: list[Hit] = field(default_factory=list)  # records left alone for a human

    def counts(self) -> Counter:
        return Counter((s.location, s.action) for s in self.steps)


@dataclass
class Applied:
    """What `apply()` did. `stale` lists records whose text changed since Find ran."""

    deleted: list[tuple[str, str]] = field(default_factory=list)  # (location, chunk_id)
    redacted: list[tuple[str, str]] = field(default_factory=list)
    stale: list[tuple[str, str]] = field(default_factory=list)


def plan(
    hits: Iterable[Hit],
    lossless: Iterable[str] = (),
    approved: Collection[tuple[str, str]] = (),
) -> Plan:
    """Decide one action per record.

    lossless  locations of lossless stores (013.1)
    approved  (location, chunk_id) of review records a human confirmed are this person
    """
    lossless = set(lossless)
    records: dict[tuple[str, str], list[Hit]] = {}
    for h in hits:
        records.setdefault((h.location, h.chunk_id), []).append(h)

    subject_docs = {
        h.doc_id for hs in records.values() for h in hs if h.source == "metadata"
    }  # the person owns these documents

    out = Plan()
    for (location, chunk_id), hs in records.items():
        doc_id = hs[0].doc_id
        high = any(h.confidence == "high" for h in hs) or (location, chunk_id) in approved
        if location in lossless and high:
            action, reason = "invalidate", "lossless store"
        elif doc_id in subject_docs:
            # Owner tag wins over review: the customer ID is a strong identifier for the whole
            # document, including a source file whose own text only had the name.
            action, reason = "delete", "person owns the document"
        elif not high:
            out.review += hs
            continue
        elif any(h.span is None for h in hs):
            action, reason = "delete", "no span to redact"
        else:
            action, reason = "redact", "mentions the person"
        out.steps.append(Step(location, chunk_id, doc_id, action, reason, tuple(hs)))
    return out


def extend_to_documents(p: Plan, stores: Sequence[Store]) -> Plan:
    """Add a delete step for every record of an owned document that has no step yet.

    `plan()` only sees records that were hit. A source file of an owned ticket that names the
    person only by surname, or not at all, has no hit, and would survive the delete and come
    back at the next re-index. Owner tag = the whole document goes, wherever it is stored.
    """
    owned = {s.doc_id for s in p.steps if s.reason == "person owns the document"}
    if not owned:
        return p
    planned = {(s.location, s.chunk_id) for s in p.steps}
    for store in stores:
        for chunk in store.iter_chunks():
            key = (store.location, chunk.chunk_id)
            if chunk.doc_id in owned and key not in planned:
                p.steps.append(Step(*key, chunk.doc_id, "delete", "person owns the document", ()))
                p.review = [h for h in p.review if (h.location, h.chunk_id) != key]
    return p


def redact(text: str, hits: Sequence[Hit]) -> str | None:
    """Replace every hit's span with its placeholder. None if a span no longer fits the text."""
    spans = sorted({(h.span, h.kind, h.matched_text) for h in hits if h.span}, reverse=True)
    for (start, end), kind, matched in spans:
        if text[start:end] != matched:
            return None  # the record changed since Find ran; don't cut in the wrong place
        text = text[:start] + PLACEHOLDER[kind] + text[end:]
    return text


def apply(p: Plan, stores: Sequence[Store], embedder: Embedder) -> Applied:
    """Carry out the plan, one store at a time: deletes first, then redactions."""
    done = Applied()
    for store in stores:
        steps = {s.chunk_id: s for s in p.steps if s.location == store.location}
        if not steps:
            continue
        doomed = [cid for cid, s in steps.items() if s.action in ("delete", "invalidate")]
        store.delete_chunks(doomed)
        done.deleted += [(store.location, cid) for cid in doomed]

        to_redact = {cid: s for cid, s in steps.items() if s.action == "redact"}
        replaced = []
        for chunk in store.iter_chunks():
            step = to_redact.get(chunk.chunk_id)
            if step is None:
                continue
            new_text = redact(chunk.text, step.hits)
            if new_text is None:
                done.stale.append((store.location, chunk.chunk_id))
            else:
                replaced.append(replace(chunk, text=new_text))
        store.replace_chunks(replaced, embedder)
        done.redacted += [(store.location, c.chunk_id) for c in replaced]
    return done
