"""Erase across the side copies, scored on each store's own ground truth."""

from dataclasses import asdict

import pytest

from benchmark import side_copies
from benchmark.dataset import Appearance
from benchmark.side_erase import (
    SIDE_STRATEGIES,
    full_truth,
    leaks,
    measure_stores,
    record_counts,
)
from erasure_proof.ingest import index, to_chunks
from erasure_proof.records import Chunk
from erasure_proof.stores.qdrant import QdrantStore


def _run(name, dataset, embedder, tmp_path):
    store = QdrantStore.connect(":memory:", collection=f"se_{name.replace('+', '_')}")
    index(store, embedder, to_chunks([asdict(d) for d in dataset.documents]))
    sc = side_copies.build(dataset, store, embedder, tmp_path)
    stores = [store, *sc.stores]
    before = record_counts(stores)
    SIDE_STRATEGIES[name](store, sc, dataset, embedder)
    rows = measure_stores(stores, full_truth(store, sc, dataset), before, [sc.cache.location])
    return {r.store: r for r in rows}


def test_leak_rules():
    named = Appearance("q-1", "P01", "about", ["Fred Hernandez"], "standard")
    owner = Appearance("q-2", "P01", "owner", ["P01"], "self_service")
    derived = Appearance("c-3", "P01", "derived", [], "derived")
    rec = lambda text, owner_id=None: [Chunk("x", "x", owner_id, text)]
    assert leaks(named, rec("Open tickets for Fred Hernandez"), False)
    assert not leaks(named, rec("Open tickets for [NAME]"), False)
    assert not leaks(named, None, False)
    assert leaks(owner, rec("Why was I charged twice?", "P01"), False)
    assert leaks(derived, rec("anything"), False)  # a derived record leaks while it exists
    assert leaks(named, rec("Open tickets for [NAME]"), True)  # cache: existence is enough


def test_nothing_deleted_leaks_everything(dataset, embedder, tmp_path):
    r = _run("none", dataset, embedder, tmp_path)
    assert set(r) == {"qdrant", "files", "querylog", "cache"}
    for row in r.values():
        assert row.leaked == row.appearances > 0
        assert row.decoys_touched == 0


@pytest.mark.parametrize("baseline", ["naive", "keyword"])
def test_tool_leaks_less_than_baselines_overall(dataset, embedder, tmp_path, baseline):
    tool = _run("tool", dataset, embedder, tmp_path / "t")
    base = _run(baseline, dataset, embedder, tmp_path / "b")
    for name in ("files", "cache"):
        assert tool[name].leaked <= base[name].leaked, name
    assert sum(r.leaked for r in tool.values()) < sum(r.leaked for r in base.values())
    # Not the query log: keyword deletes name-only questions that the tool sends to review
    # (009). Keyword pays for it by deleting the namesake's questions too. DECISIONS.md 016.


def test_tool_query_log_leaks_are_only_name_only_questions(dataset, embedder, tmp_path):
    r = _run("tool", dataset, embedder, tmp_path)
    assert set(r["querylog"].leaked_by_role) <= {"about"}  # self-service rows all go
    assert r["cache"].leaked == 0
    for name in ("qdrant", "files", "querylog"):
        assert r[name].decoys_touched == 0, name  # outside the cache, no namesake is touched


def test_review_closes_the_query_log_gap(dataset, embedder, tmp_path):
    tool = _run("tool", dataset, embedder, tmp_path / "t")
    reviewed = _run("tool+review", dataset, embedder, tmp_path / "r")
    assert reviewed["querylog"].leaked < tool["querylog"].leaked
