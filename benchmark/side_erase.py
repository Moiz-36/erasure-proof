"""Erase across every store: does the person survive in the source files, query log or cache?

The vector DB benchmark (`baseline`) only measures the chunks. A real deletion also has to reach
the side copies (013), so this runs each strategy over the vector DB *and* the side copies, then
scores every store on its own ground truth. Never the tool's own Verify (006).

When a ground-truth appearance counts as leaked, per store:

  vectors, files  the record still exists and still contains how the person was written.
  query log       the row still exists and contains how they were written, or is still logged
                  under their user ID (a self-service question has no identifier, only the tag).
  cache           the entry still exists. A derived entry (built from their chunk) can carry
                  their data without naming them, so its text can't tell us it's clean.

Collateral: a decoy appearance (a namesake) is "touched" when its record was deleted or its
surface no longer in the text. In the cache that only costs a cache miss.

The baselines here are generous: naive deletes by owner tag in every store, keyword matches the
exact name and email in every store. A real "naive" deletion usually only touches the vector DB,
which is what the `baseline` command measures. See DECISIONS.md 016.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

from benchmark.baselines import _tool
from benchmark.dataset import Appearance, Dataset
from benchmark.side_copies import SideCopies
from erasure_proof.embed import Embedder
from erasure_proof.records import Chunk
from erasure_proof.stores.base import Store
from erasure_proof.stores.qdrant import QdrantStore

# A side strategy gets the vector store, the side copies, the dataset and the embedder.
SideStrategy = Callable[[QdrantStore, SideCopies, Dataset, Embedder], dict | None]


def _none(store, side, dataset, embedder) -> None:
    """Reference point: everything is still there."""


def _naive(store, side, dataset, embedder) -> None:
    """Delete every record tagged with the person's customer ID, in every store."""
    ids = {p.person_id for p in dataset.planted}
    for s in [store, *side.stores]:
        s.delete_chunks([c.chunk_id for c in s.iter_chunks() if c.owner_id in ids])


def _keyword(store, side, dataset, embedder) -> None:
    """Naive, plus delete any record containing an exact full name or email, in every store."""
    _naive(store, side, dataset, embedder)
    needles = [x for p in dataset.planted for x in (p.full, p.email)]
    for s in [store, *side.stores]:
        s.delete_chunks([c.chunk_id for c in s.iter_chunks() if any(n in c.text for n in needles)])


def _tool_side(store, side, dataset, embedder, review: bool = False) -> dict:
    return _tool(store, dataset, embedder, review, side.stores, side.truth)


SIDE_STRATEGIES: dict[str, SideStrategy] = {
    "none": _none,
    "naive": _naive,
    "keyword": _keyword,
    "tool": _tool_side,
    "tool+review": lambda *a: _tool_side(*a, review=True),
}


@dataclass
class StoreResult:
    store: str  # short name: qdrant, files, querylog, cache
    appearances: int = 0
    leaked: int = 0
    leaked_by_role: dict[str, int] = field(default_factory=dict)
    leaked_by_form: dict[str, int] = field(default_factory=dict)
    decoys_total: int = 0
    decoys_touched: int = 0
    records_before: int = 0
    records_after: int = 0

    @property
    def leak_rate(self) -> float:
        return self.leaked / self.appearances if self.appearances else 0.0

    def to_dict(self) -> dict:
        return asdict(self) | {"leak_rate": self.leak_rate}


def _records(store: Store) -> dict[str, list[Chunk]]:
    """doc_id -> its records. The truth is keyed by doc_id; a document may have several chunks."""
    out: dict[str, list[Chunk]] = {}
    for c in store.iter_chunks():
        out.setdefault(c.doc_id, []).append(c)
    return out


def leaks(a: Appearance, records: Sequence[Chunk] | None, whole_record: bool) -> bool:
    """Is this appearance still there? `whole_record`: any surviving record counts (the cache)."""
    if not records:
        return False
    if whole_record or a.form == "derived":
        return True
    return any(
        any(s in c.text for s in a.surfaces)
        or (c.owner_id is not None and c.owner_id in a.surfaces)
        for c in records
    )


def measure_stores(
    stores: Sequence[Store],
    truth: dict[str, Sequence[Appearance]],
    before: dict[str, int],
    whole_record: Sequence[str] = (),
) -> list[StoreResult]:
    """Score each store in `truth` against what is left in it now."""
    by_location = {s.location: s for s in stores}
    out = []
    for location, rows in truth.items():
        records = _records(by_location[location])
        r = StoreResult(
            store=location.split(":", 1)[0],
            records_before=before.get(location, 0),
            records_after=sum(len(v) for v in records.values()),
        )
        whole = location in whole_record
        roles: Counter = Counter()
        forms: Counter = Counter()
        for a in rows:
            if a.role == "decoy":
                r.decoys_total += 1
                r.decoys_touched += not leaks(a, records.get(a.doc_id), whole)
                continue
            r.appearances += 1
            if leaks(a, records.get(a.doc_id), whole):
                r.leaked += 1
                roles[a.role] += 1
                forms[a.form] += 1
        r.leaked_by_role = dict(roles)
        r.leaked_by_form = dict(forms)
        out.append(r)
    return out


def full_truth(store: QdrantStore, side: SideCopies, dataset: Dataset) -> dict:
    """Ground truth for every store, the vector DB first."""
    return {store.location: list(dataset.appearances), **side.truth}


def record_counts(stores: Sequence[Store]) -> dict[str, int]:
    return {s.location: sum(1 for _ in s.iter_chunks()) for s in stores}
