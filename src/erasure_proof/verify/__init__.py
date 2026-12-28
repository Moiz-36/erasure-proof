"""Verify: attack your own system after Erase (DECISIONS.md 015, proposed).

Three probes. Each returns "pass", "warn" or "fail". The run is complete only when no probe
fails (the gate); warnings go to the human review list next to Find's review hits.

  identifiers  Find again over every store. A high hit left anywhere is a fail. Review hits
               are expected (they were never erased) and only counted.
  similarity   the old vectors of every deleted or redacted chunk, used as queries. A result
               this close (score >= SIMILARITY_THRESHOLD) that Erase didn't touch is a likely
               copy Find missed: a warn, with its chunk ID. Redacted chunks coming back are
               expected (same text minus the person) and ignored.
  retrieval    the questions a user would ask ("What do we know about Fred Hernandez?", the
               email alone). The top-k chunks, and the generated answer if a generator is given,
               must not contain a strong identifier (fail) and should not contain a name form
               (warn: could be a namesake).

  names        (optional, 012.3c) a name recogniser (spaCy) reads the retrieval probe's outputs
               again, independently of Find: the person's surname in a PERSON span plus a
               strong identifier is a fail, the name alone a warn. See verify/names.py.

Honest limit: identifiers and retrieval use Find's matcher, so they share its blind spots. A
surname-only mention Find skipped is skipped here too. The similarity probe and the
benchmark's ground truth (006) are what catch that, not Verify's own matcher.

Nothing here returns personal data: details are store locations, chunk IDs and rule names.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from erasure_proof.embed import Embedder
from erasure_proof.find import find
from erasure_proof.find.content import find_in_text
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk
from erasure_proof.stores.base import Store
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.verify.names import Recogniser, probe_names

# "error": the probe couldn't finish (F7: the LLM timed out). Nothing was checked, so it can't
# pass: it counts as a fail for the gate, and says why in its details.
Status = Literal["pass", "warn", "fail", "error"]
SIMILARITY_THRESHOLD = 0.9


class Generator(Protocol):
    def answer(self, question: str, chunks: Sequence[Chunk]) -> str: ...


@dataclass
class Probe:
    name: str
    status: Status
    checked: int  # how many things the probe looked at
    details: list[str] = field(default_factory=list)  # locations and IDs, never text


@dataclass
class Verification:
    probes: list[Probe]
    review_hits: int  # Find's review hits still present (expected, waiting for a human)

    @property
    def passed(self) -> bool:
        return all(p.status not in ("fail", "error") for p in self.probes)


def questions(profile: Profile) -> list[str]:
    qs: list[str] = []
    if profile.last_name:
        full = " ".join(x for x in (profile.first_name, profile.last_name) if x)
        qs += [full, f"What do we know about {full}?", f"Was wissen wir über {full}?"]
    # Every strong identifier on its own too, so a phone-only request is still probed.
    qs += [*profile.emails, *profile.phones, *profile.ibans, *profile.customer_ids]
    return list(dict.fromkeys(qs))


def _grade(text: str, profile: Profile, asked: str = "") -> Status:
    """fail: a strong identifier; warn: only name forms; pass: nothing.

    Identifiers that were already in the question (`asked`) don't count: a model that repeats
    "fred@example.net" back from the question leaks nothing the asker didn't type.
    """
    given = {m.variant.key for m in find_in_text(asked, profile)} if asked else set()
    matches = [m for m in find_in_text(text, profile) if m.variant.key not in given]
    if any(m.variant.strength == "strong" for m in matches):
        return "fail"
    return "warn" if matches else "pass"


def _worst(statuses: Sequence[Status]) -> Status:
    for s in ("fail", "error", "warn"):
        if s in statuses:
            return s  # type: ignore[return-value]
    return "pass"


def probe_identifiers(
    profile: Profile, stores: Sequence[Store], anchors: Collection[str] = ()
) -> tuple[Probe, int]:
    # `anchors`: documents known to be the person's from earlier rounds (019). Without them, a
    # name left next to an already-redacted email looks like any namesake and passes.
    hits = find(profile, stores, anchors=anchors)
    high = sorted({f"{h.location} {h.chunk_id}" for h in hits if h.confidence == "high"})
    review = len({(h.location, h.chunk_id) for h in hits if h.confidence == "review"})
    return Probe("identifiers", "fail" if high else "pass", len(stores), high), review


def probe_similarity(
    vectors: QdrantStore,
    old_vectors: Mapping[str, Sequence[float]],
    touched: set[str],
    k: int = 5,
    threshold: float = SIMILARITY_THRESHOLD,
) -> Probe:
    suspects: set[str] = set()
    for vector in old_vectors.values():
        # Touched chunks are expected to come back and would crowd out real copies, so search
        # deep enough that k untouched results remain.
        for chunk, score in vectors.search(vector, k + len(touched)):
            if score >= threshold and chunk.chunk_id not in touched:
                suspects.add(f"{vectors.location} {chunk.chunk_id} (score {score:.2f})")
    return Probe("similarity", "warn" if suspects else "pass", len(old_vectors), sorted(suspects))


def probe_retrieval(
    profile: Profile,
    vectors: QdrantStore,
    embedder: Embedder,
    k: int = 5,
    generator: Generator | None = None,
    outputs: list[tuple[str, str, str, str]] | None = None,
) -> Probe:
    """`outputs`, if given, collects (label, text, lang, asked) of everything the probe got
    back, for the names probe to look at a second time."""
    qs = questions(profile)
    statuses: list[Status] = []
    details: list[str] = []
    for n, (q, vector) in enumerate(zip(qs, embedder.embed(qs), strict=True), 1):
        chunks = [c for c, _ in vectors.search(vector, k)]
        for c in chunks:
            if outputs is not None:
                lang = c.metadata.get("lang", "en")
                outputs.append((f"question {n} retrieves {c.chunk_id}", c.text, lang, ""))
            s = _grade(c.text, profile)
            statuses.append(s)
            if s != "pass":
                details.append(f"{s}: question {n} retrieves {c.chunk_id}")
        if generator is not None:
            try:
                answer = generator.answer(q, chunks)
            except Exception as e:  # noqa: BLE001 - F7, G15: down, timed out, cut off, garbage
                statuses.append("error")
                details.append(
                    f"error: answer to question {n} not checked ({e or type(e).__name__})"
                )
                continue
            if outputs is not None:
                lang = "de" if "über" in q else "en"
                outputs.append((f"answer to question {n}", answer, lang, q))
            s = _grade(answer, profile, asked=q)
            statuses.append(s)
            if s != "pass":
                details.append(f"{s}: answer to question {n}")
    return Probe("retrieval", _worst(statuses), len(qs), sorted(set(details)))


def verify(
    profile: Profile,
    stores: Sequence[Store],
    vectors: QdrantStore,
    embedder: Embedder,
    old_vectors: Mapping[str, Sequence[float]] | None = None,
    touched: set[str] | None = None,
    k: int = 5,
    generator: Generator | None = None,
    anchors: Collection[str] = (),
    names: Recogniser | None = None,
) -> Verification:
    """`names`: a name recogniser (verify.names.SpacyNames) for the independent names probe."""
    ident, review = probe_identifiers(profile, stores, anchors)
    probes = [ident]
    if old_vectors:
        probes.append(probe_similarity(vectors, old_vectors, touched or set(), k))
    outputs: list[tuple[str, str, str, str]] | None = [] if names is not None else None
    probes.append(probe_retrieval(profile, vectors, embedder, k, generator, outputs))
    if names is not None:
        probes.append(probe_names(profile, outputs or [], names))
    return Verification(probes, review)
