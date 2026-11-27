"""The deletion strategies compared in the benchmark: three baselines and the tool itself."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from statistics import mean

from benchmark.dataset import Appearance, Dataset
from benchmark.find_eval import request_profile
from erasure_proof.embed import Embedder
from erasure_proof.pipeline import erase_person
from erasure_proof.stores.base import Store
from erasure_proof.stores.qdrant import QdrantStore

# A strategy may return a few numbers about itself (time, rounds); baselines return None.
Strategy = Callable[[QdrantStore, Dataset, Embedder], dict | None]


def no_delete(store: QdrantStore, dataset: Dataset, embedder: Embedder) -> None:
    """Reference point: everything is still there."""


def naive(store: QdrantStore, dataset: Dataset, embedder: Embedder) -> None:
    """Delete only the points whose metadata names the person as owner."""
    for p in dataset.planted:
        store.delete_by_owner(p.person_id)


def keyword(store: QdrantStore, dataset: Dataset, embedder: Embedder) -> None:
    """Naive, plus delete any chunk containing the person's exact full name or email."""
    naive(store, dataset, embedder)
    people = dataset.planted
    doomed = [
        c.chunk_id
        for c in store.iter_chunks()
        if any(p.full in c.text or p.email in c.text for p in people)
    ]
    store.delete_chunks(doomed)


def _tool(
    store: QdrantStore,
    dataset: Dataset,
    embedder: Embedder,
    review: bool,
    side_stores: Sequence[Store] = (),
    side_truth: Mapping[str, Sequence[Appearance]] | None = None,
) -> dict:
    """Run the tool for every planted person over `store` plus any `side_stores`.

    `side_truth` (location -> appearances) is only used by the perfect reviewer, to judge a
    side-copy record by that store's own ground truth. Locations without one fall back to the
    document ground truth (the vector DB and the source files share doc_ids).
    """
    runs, shown, approved, asked, asked_copies = [], 0, 0, 0, 0
    role = {(a.doc_id, a.person_id): a.role for a in dataset.appearances}
    side_truth = side_truth or {}
    for p in dataset.planted:
        reviewer = ask_delete = None
        if review:
            # A perfect human: approves a review record exactly when the ground truth says it
            # is this person. Real reviewers make mistakes, so this is a best case.
            docs = {a.doc_id for a in dataset.appearances if a.person_id == p.person_id}
            by_location = {
                loc: {a.doc_id for a in rows if a.person_id == p.person_id}
                for loc, rows in side_truth.items()
            }

            def reviewer(location, chunk_id, doc_id, docs=docs, by_location=by_location):
                nonlocal shown, approved
                yes = doc_id in by_location.get(location, docs)
                shown += 1
                approved += yes
                return yes

            # Asked "delete the whole document?" for a near-copy: yes exactly when the ground
            # truth says it's a copy of the person's document (a forward), never for a note.
            def ask_delete(q, pid=p.person_id):
                nonlocal asked, asked_copies
                asked += 1
                is_copy = role.get((q.doc_id, pid)) == "near_duplicate"
                asked_copies += is_copy
                return is_copy

        r = erase_person(
            request_profile(p),
            [store, *side_stores],
            store,
            embedder,
            reviewer=reviewer,
            ask_delete=ask_delete,
        )
        runs.append(r)
    info = {
        "complete": sum(r.complete for r in runs),
        "requests": len(runs),
        "seconds_per_request": mean(r.seconds for r in runs) if runs else 0.0,
        "rounds_max": max((len(r.rounds) for r in runs), default=0),
    }
    if review:
        info |= {
            "review_shown": shown,
            "review_approved": approved,
            "near_copies_asked": asked,
            "of_which_forwards": asked_copies,
        }
    else:
        info["review_left"] = sum(len({(h.location, h.chunk_id) for h in r.review}) for r in runs)
        info["near_copies_kept"] = sum(len(r.open_questions) for r in runs)
    return info


def tool(store: QdrantStore, dataset: Dataset, embedder: Embedder) -> dict:
    """Erasure Proof on its own: Find, Erase, Verify. Review records are left alone."""
    return _tool(store, dataset, embedder, review=False)


def tool_review(store: QdrantStore, dataset: Dataset, embedder: Embedder) -> dict:
    """Erasure Proof plus a (perfect) human working through the review list."""
    return _tool(store, dataset, embedder, review=True)


STRATEGIES: dict[str, Strategy] = {
    "none": no_delete,
    "naive": naive,
    "keyword": keyword,
    "tool": tool,
    "tool+review": tool_review,
}
