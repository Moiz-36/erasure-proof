"""One erasure request, end to end: Find -> Erase -> Verify, repeated until Verify passes.

If Verify still finds a high-confidence trace, the run goes back to Find and Erase (a redaction
can uncover nothing new, but a record that changed in between, or a copy that was written
meanwhile, can). After MAX_ROUNDS the run stops as incomplete, for a human to look at
(DECISIONS.md 006, 015).

The result holds what Phase 4's report needs: per round, the plan's counts, what was applied,
and every probe's outcome. No personal data: hits stay in memory and are dropped here.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from erasure_proof import erase
from erasure_proof.embed import Embedder
from erasure_proof.find import anchored_docs, find
from erasure_proof.profile import Profile
from erasure_proof.stores.base import Store
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.verify import Generator, Verification, verify
from erasure_proof.verify.names import Recogniser

MAX_ROUNDS = 3

# A human looking at one review record: (location, chunk_id, doc_id) -> is this the person?
Reviewer = Callable[[str, str, str], bool]
# A human asked about a redacted near-copy (014.1): delete the whole document? Default: no.
DeleteAsker = Callable[[erase.Question], bool]


@dataclass
class Round:
    plan: erase.Plan
    applied: erase.Applied
    verification: Verification
    # Keyed hash of each acted-on record's text *before* this round changed it, by
    # (location, chunk_id). Only with a `content_hash` function (005); the text is never kept.
    content_hashes: dict[tuple[str, str], str] = field(default_factory=dict)


@dataclass
class Run:
    rounds: list[Round] = field(default_factory=list)
    seconds: float = 0.0
    # Physical deletion (DECISIONS.md 017), per store that was changed: "compacted" or why not.
    physical: dict[str, str] = field(default_factory=dict)
    # Snapshots that existed when the run ended. Taken before it, they still hold the person.
    snapshots: dict[str, list[str]] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return bool(self.rounds) and self.rounds[-1].verification.passed

    @property
    def open_questions(self) -> list[erase.Question]:
        """Near-copies nobody decided on: kept, redacted, still waiting for an answer."""
        return [q for r in self.rounds for q in r.plan.questions if q not in self.answered]

    answered: set = field(default_factory=set)  # questions answered yes or no
    deleted_copies: set = field(default_factory=set)  # questions answered yes
    # Review records shown to the reviewer: (location, chunk_id) -> approved?
    reviewed: dict[tuple[str, str], bool] = field(default_factory=dict)

    @property
    def review(self) -> list:
        """Records left for a human: review hits of the last round's plan."""
        return self.rounds[-1].plan.review if self.rounds else []


def erase_person(
    profile: Profile,
    stores: Sequence[Store],
    vectors: QdrantStore,
    embedder: Embedder,
    *,
    generator: Generator | None = None,
    reviewer: Reviewer | None = None,
    ask_delete: DeleteAsker | None = None,
    max_rounds: int = MAX_ROUNDS,
    k: int = 5,
    compact: bool = True,
    spread: bool = True,
    names: Recogniser | None = None,
    content_hash: Callable[[str], str] | None = None,
) -> Run:
    """Erase one person. `vectors` is the store the RAG pipeline retrieves from (also in stores).

    Without a reviewer, review records are left alone and listed in `Run.review`. With one,
    each review record is shown to it once; approved records are erased like high ones.

    Near-copies of an owned document are redacted and listed in `Run.open_questions`. With
    `ask_delete`, each is asked once; a yes deletes the whole record.

    With `compact` (the default), every changed store that supports it rewrites its files
    afterwards, so deleted and overwritten records leave the disk, not only the index (017).

    Spreading by document (019): the doc_ids anchored by a strong identifier are remembered
    across rounds and passed to Find and Verify. Round 1 redacts the header's email, so without
    this a name-only sibling left over (a stale record, say) would look like any namesake in
    round 2, and Verify would pass. `spread=False` turns spreading off in Find only, to measure
    the difference; Verify still uses the remembered anchors and fails on what Find left.

    `names`: a name recogniser for Verify's independent names probe (012.3c), optional.

    `content_hash`: a keyed hash function (report.content_hasher). Each record about to be
    deleted or redacted is hashed first, for the deletion report (005).
    """
    t0 = time.perf_counter()
    lossless = [s.location for s in stores if getattr(s, "lossless_delete", False)]
    run = Run()
    old_vectors: dict[str, list[float]] = {}
    touched: set[str] = set()
    approved: set[tuple[str, str]] = set()
    seen: set[tuple[str, str]] = set()
    anchors: set[str] = set()  # doc_ids known to be the person's (019); no personal data
    for _ in range(max_rounds):
        hits = find(profile, stores, spread=spread, anchors=anchors if spread else ())
        anchors |= anchored_docs(hits)
        p = erase.plan(hits, lossless, approved)
        if reviewer is not None:
            records = {(h.location, h.chunk_id, h.doc_id) for h in p.review}
            for location, chunk_id, doc_id in sorted(records):
                if (location, chunk_id) not in seen:
                    seen.add((location, chunk_id))
                    yes = reviewer(location, chunk_id, doc_id)
                    run.reviewed[(location, chunk_id)] = yes
                    if yes:
                        approved.add((location, chunk_id))
            p = erase.plan(hits, lossless, approved)
        p = erase.extend_to_documents(p, stores)
        # Keep the old vectors before they're gone: Verify probes with them. In memory only.
        acted = [s.chunk_id for s in p.steps if s.location == vectors.location]
        old_vectors |= vectors.get_vectors(acted)
        touched |= set(acted)
        p = erase.ask_near_copies(p, vectors.location, old_vectors)

        hashes = _hash_before(p, stores, content_hash) if content_hash else {}
        applied = erase.apply(p, stores, embedder)
        if ask_delete is not None:
            yes = []
            for q in p.questions:
                run.answered.add(q)
                if ask_delete(q):
                    yes.append(q.chunk_id)
                    run.deleted_copies.add(q)
            vectors.delete_chunks(yes)
            applied.deleted += [(vectors.location, c) for c in yes]
        v = verify(
            profile,
            stores,
            vectors,
            embedder,
            old_vectors,
            touched,
            k,
            generator,
            anchors=anchors,
            names=names,
        )
        run.rounds.append(Round(p, applied, v, hashes))
        if v.passed:
            break
    if compact:
        _compact(run, stores)
    run.seconds = time.perf_counter() - t0
    return run


def _hash_before(
    p: erase.Plan, stores: Sequence[Store], content_hash: Callable[[str], str]
) -> dict[tuple[str, str], str]:
    """Keyed hash of every record the plan acts on, read just before it changes."""
    wanted = {(s.location, s.chunk_id) for s in p.steps}
    out = {}
    for store in stores:
        if not any(loc == store.location for loc, _ in wanted):
            continue
        for chunk in store.iter_chunks():
            key = (store.location, chunk.chunk_id)
            if key in wanted:
                out[key] = content_hash(chunk.text)
    return out


def _compact(run: Run, stores: Sequence[Store]) -> None:
    """Rewrite the files of every store this run changed (deleted, redacted or invalidated in).

    A redaction counts: an overwrite leaves the old version in the segment just like a delete.
    """
    changed = {loc for r in run.rounds for loc, _ in r.applied.deleted + r.applied.redacted}
    for store in stores:
        if store.location not in changed or not hasattr(store, "compact"):
            continue
        done = store.compact()
        run.physical[store.location] = "compacted" if done else "nothing on disk (in-memory)"
        run.snapshots[store.location] = store.snapshots()
