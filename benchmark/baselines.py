"""The deletion strategies the tool is compared against."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from benchmark.dataset import Person
from erasure_proof.stores.qdrant import QdrantStore

Strategy = Callable[[QdrantStore, Sequence[Person]], None]


def no_delete(store: QdrantStore, people: Sequence[Person]) -> None:
    """Reference point: everything is still there."""


def naive(store: QdrantStore, people: Sequence[Person]) -> None:
    """Delete only the points whose metadata names the person as owner."""
    for p in people:
        store.delete_by_owner(p.person_id)


def keyword(store: QdrantStore, people: Sequence[Person]) -> None:
    """Naive, plus delete any chunk containing the person's exact full name or email."""
    naive(store, people)
    doomed = [
        c.chunk_id
        for c in store.iter_chunks()
        if any(p.full in c.text or p.email in c.text for p in people)
    ]
    store.delete_chunks(doomed)


STRATEGIES: dict[str, Strategy] = {"none": no_delete, "naive": naive, "keyword": keyword}
