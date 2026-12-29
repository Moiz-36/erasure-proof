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
from erasure_proof.errors import ErasureProofError
from erasure_proof.find import Hit, anchored_docs, find
from erasure_proof.profile import Profile
from erasure_proof.records import DERIVED_FROM, Chunk
from erasure_proof.stores.base import Store, cited_id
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
    # Stores whose snapshots couldn't be listed (F9), with why: someone must look by hand.
    snapshots_unknown: dict[str, str] = field(default_factory=dict)

    # Records a store could not read (a symlink, an unsupported file type), per location:
    # path -> why. Nobody looked at them, so the run can't be complete (attack report #7).
    unscanned: dict[str, dict[str, str]] = field(default_factory=dict)

    # The real IDs of points this tool didn't create (G14), by chunk_id, for the report.
    point_ids: dict[str, str] = field(default_factory=dict)
    # Records whose ID the data repeats (A7): (location, chunk_id) -> the ID as written there.
    cited_ids: dict[tuple[str, str], str] = field(default_factory=dict)

    # Set when this run finishes one that was interrupted after it had changed
    # records (E24, 022: the user's decision). Finding nothing is then "already erased", not a
    # typo, so the run can be complete once Verify passes.
    resumes_erasure: bool = False

    @property
    def nothing_found(self) -> bool:
        """No round had anything to delete or redact (FINDINGS E1).

        Usually a wrong identifier (a typo in the email), sometimes a person the company truly
        holds nothing on. Either way it is not an erasure, so the run is never "complete".
        """
        if self.resumes_erasure:
            return False
        return bool(self.rounds) and not any(r.plan.steps for r in self.rounds)

    @property
    def complete(self) -> bool:
        return (
            bool(self.rounds)
            and self.rounds[-1].verification.passed
            and not self.unscanned
            and not self.nothing_found
        )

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
    before_change: Callable[[], None] | None = None,
    resuming: bool = False,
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

    `before_change`: called once, just before the first record is changed (never if nothing
    is found). The CLI marks its run journal there (E24), so a re-run knows whether the run it
    resumes had erased anything.

    `resuming`: this run finishes an earlier one that had already changed records. Finding
    nothing is then "already erased", and every store is compacted, because nobody knows
    which ones the earlier run changed (G2).

    The vector store is erased last (G1). It alone holds the owner tags and the chunk IDs that
    cached answers were built from, so a run that dies earlier can still find what is left.
    """
    t0 = time.perf_counter()
    load_model(embedder)  # F2: fail here, while nothing has been changed yet
    vectors.check_vectors(embedder.dim)
    lossless = [s.location for s in stores if getattr(s, "lossless_delete", False)]
    run = Run(resumes_erasure=resuming)
    side_copies = [s for s in stores if s.location != vectors.location]
    vectors_last = side_copies + [s for s in stores if s.location == vectors.location]
    old_vectors: dict[str, list[float]] = {}
    touched: set[str] = set()
    approved: set[tuple[str, str]] = set()
    seen: set[tuple[str, str]] = set()
    unsure: dict[tuple[str, str], Hit] = {}  # T20: kept for a human, whatever later rounds see
    anchors: set[str] = set()  # doc_ids known to be the person's (019); no personal data
    for _ in range(max_rounds):
        hits = find(profile, stores, spread=spread, anchors=anchors if spread else ())
        anchors |= anchored_docs(hits)
        not_owned, shared = erase.shared_documents(hits, stores)
        unsure |= {(h.location, h.chunk_id): h for h in shared}
        hits += shared
        p = erase.plan(hits, lossless, approved, not_owned)
        if reviewer is not None:
            records = {(h.location, h.chunk_id, h.doc_id) for h in p.review}
            for location, chunk_id, doc_id in sorted(records):
                if (location, chunk_id) not in seen:
                    seen.add((location, chunk_id))
                    yes = reviewer(location, chunk_id, doc_id)
                    run.reviewed[(location, chunk_id)] = yes
                    if yes:
                        approved.add((location, chunk_id))
            p = erase.plan(hits, lossless, approved, not_owned)
        p = erase.extend_to_documents(p, stores, not_owned)
        for s in p.steps:
            unsure.pop((s.location, s.chunk_id), None)
        # Once the person's own chunk is gone, nothing ties these to them in a later round.
        p.review += [h for h in unsure.values() if h not in p.review]
        # Keep the old vectors before they're gone: Verify probes with them. In memory only.
        acted = [s.chunk_id for s in p.steps if s.location == vectors.location]
        old_vectors |= vectors.get_vectors(acted)
        touched |= set(acted)
        run.point_ids |= vectors.foreign_ids(acted)
        run.cited_ids |= _cited_ids(p, stores)
        p = erase.ask_near_copies(p, vectors.location, old_vectors)

        hashes = _hash_before(p, stores, content_hash) if content_hash else {}
        if p.steps and before_change is not None:
            before_change()
            before_change = None  # once
        applied = erase.apply(p, vectors_last, embedder)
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
    if run.rounds:
        _invalidate_late_derived(run, stores)
    for store in stores:
        skipped = getattr(store, "unscanned", None)
        if skipped:
            run.unscanned[store.location] = dict(skipped)
    if compact:
        _compact(run, stores)
    run.seconds = time.perf_counter() - t0
    return run


def load_model(embedder: Embedder) -> None:
    """Embed one string so a lazily loaded model loads now (F2).

    The model is first needed to re-embed redacted records, which happens after the deletes.
    If it can't load there (offline, out of memory), the run stops halfway with no report.
    Loading it up front turns that into a clean failure before anything is touched.
    """
    try:
        embedder.embed(["warm-up"])
    except Exception as e:  # any load error; KeyboardInterrupt still goes through
        raise ErasureProofError(
            f"The embedding model could not be loaded ({e}). Nothing was changed. "
            "Check the network (the model downloads once) and free memory, then run again."
        ) from e


def _cited_ids(p: erase.Plan, stores: Sequence[Store]) -> dict[tuple[str, str], str]:
    store_at = {s.location: s for s in stores}
    keys = {(x.location, x.chunk_id) for x in (*p.steps, *p.review)}
    return {
        (loc, cid): cited
        for loc, cid in keys
        if loc in store_at and (cited := cited_id(store_at[loc], cid)) != cid
    }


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


def _invalidate_late_derived(run: Run, stores: Sequence[Store]) -> None:
    """Drop cache entries built from a chunk this run deleted or redacted (FINDINGS E23).

    Find flags a cache entry while its source chunk is still there to be hit. The RAG app can
    still cache an answer from that chunk while the run is going on, after the chunk is gone,
    and Find would never see the link again. So, last thing: any entry whose sources include a
    chunk the run acted on is invalidated, and counted as deleted in the last round.

    A4: so is an entry with a source that isn't there any more. A re-index replaced it, and nobody
    can tell whose answer it was.
    """
    acted = {pair for r in run.rounds for pair in r.applied.deleted + r.applied.redacted}
    for store in stores:
        source = getattr(store, "derived_location", None)
        if source is None:
            continue
        mine = {run.cited_ids.get((loc, cid), cid) for loc, cid in acted if loc == source}
        entries = [c for c in store.iter_chunks() if (store.location, c.chunk_id) not in acted]
        there = next((s for s in stores if s.location == source), None)
        stale = stale_answers(entries, mine, there)
        if stale:
            store.delete_chunks(stale)
            run.rounds[-1].applied.deleted += [(store.location, cid) for cid in stale]


def stale_answers(entries: Sequence[Chunk], gone: set[str], sources: Store | None) -> list[str]:
    """IDs of the cached answers built from a chunk in `gone`, or from one `sources` lacks."""
    cited = {c.chunk_id: set(c.metadata.get(DERIVED_FROM, ())) for c in entries}
    if sources is not None and any(cited.values()):
        there = {cited_id(sources, c.chunk_id) for c in sources.iter_chunks()}
        gone = gone | (set().union(*cited.values()) - there)
    return [entry for entry, ids in cited.items() if ids & gone]


def compaction(store) -> tuple[bool, str]:
    """Compact one store: (did it work, what to tell the operator). Never raises."""
    try:
        done = store.compact()
    except TimeoutError as e:
        # FINDINGS F4: this happens after the erasure. Crashing here loses the report for an
        # erasure that did happen, so it becomes a gap. The optimizer usually finishes on its
        # own later; nobody has confirmed it, so the report doesn't claim it.
        return False, (
            f"compaction not confirmed: {e}. The deleted text may still be in the segment "
            "files until it finishes; check later that the collection's status is green"
        )
    except Exception as e:  # noqa: BLE001 - F9: after the erasure, any failure is a gap
        return False, f"compaction failed: {e}. The deleted text may still be in the segment files"
    if not done:
        return True, "nothing on disk (in-memory)"
    if not store.compaction_checked:
        return True, "compacted, but not checked: this server doesn't show its segments"  # G18
    return True, "compacted"


def _compact(run: Run, stores: Sequence[Store]) -> None:
    """Rewrite the files of every store this run changed (deleted, redacted or invalidated in).

    A redaction counts: an overwrite leaves the old version in the segment just like a delete.
    """
    changed = {loc for r in run.rounds for loc, _ in r.applied.deleted + r.applied.redacted}
    for store in stores:
        if not hasattr(store, "compact"):
            continue
        if store.location not in changed and not run.resumes_erasure:
            continue
        _, run.physical[store.location] = compaction(store)
        try:
            run.snapshots[store.location] = store.snapshots()
        except Exception as e:  # noqa: BLE001 - F9: permissions, connection; never a crash here
            run.snapshots_unknown[store.location] = str(e).splitlines()[0]
