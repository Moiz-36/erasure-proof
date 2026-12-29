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

Near-copies (DECISIONS.md 014.1, decided): a redacted record whose old vector is almost the same
as a document the person owns (a forwarded ticket) is still redacted, *and* gets the question
"delete the whole document?". A human answers it; if nobody does, the redacted copy is kept.
`ask_near_copies()` finds them, from the vectors only, never from the text.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from erasure_proof.embed import Embedder
from erasure_proof.find import anchored_docs
from erasure_proof.find.hits import Hit
from erasure_proof.profile import SIMILAR
from erasure_proof.records import Chunk, Path, payload_fields, with_fields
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


NEAR_COPY_THRESHOLD = 0.8  # DECISIONS.md 014.2
GUARD_FLOOR = 10  # a small store: one person can be a big share of it, and that's fine (021)
MAX_SHARE = 0.2  # above the floor, more than this is a matcher gone wrong (021)

Record = tuple[str, str]  # (location, chunk_id)


@dataclass(frozen=True)
class Question:
    """Delete this redacted record entirely? Asked of a human; the default is no (keep it)."""

    location: str
    chunk_id: str
    doc_id: str
    copy_of: str  # chunk_id of the owned document it is nearly the same as
    score: float


@dataclass
class Plan:
    steps: list[Step] = field(default_factory=list)
    review: list[Hit] = field(default_factory=list)  # records left alone for a human
    questions: list[Question] = field(default_factory=list)  # "delete the whole document?"

    def counts(self) -> Counter:
        return Counter((s.location, s.action) for s in self.steps)


@dataclass
class Applied:
    """What `apply()` did. `stale` lists records whose text changed since Find ran."""

    deleted: list[tuple[str, str]] = field(default_factory=list)  # (location, chunk_id)
    redacted: list[tuple[str, str]] = field(default_factory=list)
    stale: list[tuple[str, str]] = field(default_factory=list)


def shared_documents(hits: Sequence[Hit], stores: Sequence[Store]) -> tuple[set[Record], list[Hit]]:
    """Records that share a doc_id with the person's document but may not be theirs (T20).

    An owner tag on one chunk takes the whole document with it, because a source file has no tag
    of its own. But a doc_id can be reused, by accident or on purpose, and then someone else's
    records would go too. Returns the records that must not be deleted for their doc_id alone,
    and a review hit for each one that nobody owns, so a human decides.
    """
    mine = {(h.location, h.chunk_id) for h in hits if h.source == "metadata"}
    subject_docs = {h.doc_id for h in hits if h.source == "metadata"}
    if not subject_docs:
        return set(), []
    others: set[Record] = set()
    contested: set[str] = set()  # doc_ids another owner uses too
    untagged: dict[Record, str] = {}
    clashing: set[Record] = set()
    for store in stores:
        files: dict[str, list[Record]] = {}
        for chunk in store.iter_chunks():
            key = (store.location, chunk.chunk_id)
            if chunk.doc_id not in subject_docs or key in mine:
                continue
            if chunk.owner_id is not None:
                others.add(key)
                contested.add(chunk.doc_id)
            else:
                untagged[key] = chunk.doc_id
                files.setdefault(chunk.doc_id, []).append(key)
        if getattr(store, "one_record_per_document", False):
            clashing |= {key for keys in files.values() if len(keys) > 1 for key in keys}
    unsure = clashing | {key for key, doc_id in untagged.items() if doc_id in contested}
    review = [
        Hit(
            loc,
            cid,
            untagged[loc, cid],
            "document",
            "customer_id",
            "shared_doc_id",
            None,
            "",
            "review",
        )
        for loc, cid in sorted(unsure)
    ]
    return others | unsure, review


def plan_all(
    hits: Sequence[Hit],
    stores: Sequence[Store],
    lossless: Iterable[str] = (),
    approved: Collection[Record] = (),
) -> Plan:
    """The whole plan for one request: what a run would do, and what a dry run shows."""
    not_owned, unsure = shared_documents(hits, stores)
    p = plan([*hits, *unsure], lossless, approved, not_owned)
    return extend_to_documents(p, stores, not_owned)


def plan(
    hits: Iterable[Hit],
    lossless: Iterable[str] = (),
    approved: Collection[Record] = (),
    not_owned: Collection[Record] = (),
) -> Plan:
    """Decide one action per record.

    lossless  locations of lossless stores (013.1)
    approved  (location, chunk_id) of review records a human confirmed are this person
    not_owned records that only share a doc_id with the person's document (T20)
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
        elif doc_id in subject_docs and (location, chunk_id) not in not_owned:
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
            if (location, chunk_id) not in approved:
                # Unlike a name, a similar email isn't settled by the person's own email beside it.
                unsettled = [h for h in hs if h.rule == SIMILAR and h.confidence == "review"]
                out.review += unsettled
                hs = [h for h in hs if h not in unsettled]
        out.steps.append(Step(location, chunk_id, doc_id, action, reason, tuple(hs)))
    return out


def extend_to_documents(
    p: Plan, stores: Sequence[Store], not_owned: Collection[Record] = ()
) -> Plan:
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
            if chunk.doc_id in owned and key not in planned and key not in not_owned:
                p.steps.append(Step(*key, chunk.doc_id, "delete", "person owns the document", ()))
                p.review = [h for h in p.review if (h.location, h.chunk_id) != key]
    return p


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    return dot / norm if norm else 0.0


def ask_near_copies(
    p: Plan,
    location: str,
    old_vectors: Mapping[str, Sequence[float]],
    threshold: float = NEAR_COPY_THRESHOLD,
) -> Plan:
    """Add a question for every redact step in `location` that is a near-copy of an owned doc."""
    owned = [s.chunk_id for s in p.steps if s.location == location and s.action == "delete"]
    owned = [c for c in owned if c in old_vectors]
    asked = {(q.location, q.chunk_id) for q in p.questions}
    for s in p.steps:
        if s.location != location or s.action != "redact" or s.chunk_id not in old_vectors:
            continue
        if (s.location, s.chunk_id) in asked or not owned:
            continue
        score, copy_of = max((_cosine(old_vectors[s.chunk_id], old_vectors[o]), o) for o in owned)
        if score >= threshold:
            p.questions.append(Question(s.location, s.chunk_id, s.doc_id, copy_of, score))
    return p


def redact(text: str, hits: Sequence[Hit]) -> str | None:
    """Replace every hit's span with its placeholder. None if a span no longer fits the text."""
    spans = sorted({(h.span, h.kind, h.matched_text) for h in hits if h.span}, reverse=True)
    for (start, end), kind, matched in spans:
        if text[start:end] != matched:
            return None  # the record changed since Find ran; don't cut in the wrong place
        text = text[:start] + PLACEHOLDER[kind] + text[end:]
    return text


def redact_record(chunk: Chunk, hits: Sequence[Hit]) -> Chunk | None:
    """`redact` for the text and every payload field that has a hit (G9). None if any changed."""
    values: dict[Path, str] = {(): chunk.text, **dict(payload_fields(chunk))}
    new: dict[Path, str] = {}
    for path in {h.field for h in hits if h.span}:
        if path not in values:
            return None
        text = redact(values[path], [h for h in hits if h.field == path])
        if text is None:
            return None
        new[path] = text
    return with_fields(chunk, new)


def anchors_its_document(hits: Iterable[Hit]) -> bool:
    """A hit here says whose document this is; its name-only siblings depend on it (019)."""
    return bool(anchored_docs(hits))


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
            new = redact_record(chunk, step.hits)
            if new is None:
                done.stale.append((store.location, chunk.chunk_id))
            else:
                replaced.append(new)
        # G1: a large redaction is written in batches (G12). The chunk with the email is what
        # ties a name-only sibling to this person (019), so it is redacted last: a run that
        # dies between batches still finds the siblings next time.
        replaced.sort(key=lambda c: anchors_its_document(to_redact[c.chunk_id].hits))
        store.replace_chunks(replaced, embedder)
        done.redacted += [(store.location, c.chunk_id) for c in replaced]
    return done
