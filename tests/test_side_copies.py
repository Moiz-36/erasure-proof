"""Side-copy stores (files, query log, semantic cache), provenance in Find, and the `find` CLI."""

import json
from dataclasses import asdict

import pytest
from qdrant_client import QdrantClient
from typer.testing import CliRunner

from benchmark import side_copies
from benchmark.find_eval import evaluate_locations
from erasure_proof import cli
from erasure_proof.find import find
from erasure_proof.ingest import index, to_chunks
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk
from erasure_proof.stores.files import SourceFileStore
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.stores.query_log import QueryLogStore
from erasure_proof.stores.semantic_cache import SemanticCache, split_entry
from tests.test_find import FRED, ListStore

# ---- adapters ----


def test_source_files_round_trip_and_delete(tmp_path):
    store = SourceFileStore(tmp_path / "src")
    store.write([("doc-0001", "Fred Hernandez called."), ("doc-0002", "Nothing here.")])
    chunks = list(store.iter_chunks())
    assert [(c.chunk_id, c.doc_id) for c in chunks] == [
        ("doc-0001.txt", "doc-0001"),
        ("doc-0002.txt", "doc-0002"),
    ]
    store.delete_chunks(["doc-0001.txt"])
    assert [c.doc_id for c in store.iter_chunks()] == ["doc-0002"]


def test_source_files_refuse_paths_outside_root(tmp_path):
    (tmp_path / "keep.txt").write_text("x", encoding="utf-8")
    store = SourceFileStore(tmp_path / "src")
    store.write([("doc-0001", "x")])
    with pytest.raises(ValueError):
        store.delete_chunks(["../keep.txt"])
    assert (tmp_path / "keep.txt").exists()


def test_query_log_owner_tag_and_delete(tmp_path):
    log = QueryLogStore(tmp_path / "log.jsonl")
    a = log.append("Why was I charged twice?", user_id="P01")
    b = log.append("How do I reset a password?")
    chunks = {c.chunk_id: c for c in log.iter_chunks()}
    assert chunks[a].owner_id == "P01" and chunks[b].owner_id is None
    log.delete_chunks([a])
    assert [c.chunk_id for c in log.iter_chunks()] == [b]
    assert not (tmp_path / "log.jsonl.tmp").exists()


def test_missing_query_log_is_empty(tmp_path):
    assert list(QueryLogStore(tmp_path / "none.jsonl").iter_chunks()) == []


def test_semantic_cache_put_lookup_delete(embedder):
    cache = SemanticCache(QdrantClient(location=":memory:"), "c")
    assert cache.lookup(embedder.embed(["q"])[0]) is None  # no collection yet
    cache.recreate(embedder.dim)
    v = embedder.embed(["what about fred"])[0]
    cache.put("c-1", "what about fred", v, "This customer has one open ticket.", ["doc-1#0"])
    hit = cache.lookup(v)
    assert hit is not None and hit.metadata["derived_from"] == ["doc-1#0"]
    assert split_entry(hit.text) == ("what about fred", "This customer has one open ticket.")
    assert cache.lookup(embedder.embed(["totally different words here"])[0]) is None
    cache.delete_chunks(["c-1"])
    assert cache.count() == 0


# ---- provenance ----


def _cache_entry(cid: str, text: str, sources: list[str]) -> Chunk:
    return Chunk(cid, cid, None, text, {"derived_from": sources})


def test_cache_answer_without_name_found_through_its_source():
    docs = ListStore([Chunk("d1#0", "d1", "P01", "Ticket from Fred Hernandez.")])
    cache = ListStore(
        [_cache_entry("c-1", "Q: open tickets?\nA: This customer has one.", ["d1#0"])],
        location="list:cache",
    )
    hits = find(FRED, [cache, docs])  # order must not matter: resolved after all stores
    derived = [h for h in hits if h.source == "derived"]
    assert [(h.chunk_id, h.confidence, h.matched_text) for h in derived] == [("c-1", "high", "")]
    assert not [
        h for h in find(FRED, [cache, docs], provenance=False) if h.location == "list:cache"
    ]


def test_derived_confidence_follows_the_source():
    # Source only names Fred (weak) -> the derived hit is review, not high (rule 009).
    docs = ListStore([Chunk("d1#0", "d1", "E01", "Meeting with Fred Hernandez.")])
    cache = ListStore([_cache_entry("c-1", "A: noted", ["d1#0", "d9#0"])], location="list:cache")
    derived = [h for h in find(FRED, [docs, cache]) if h.source == "derived"]
    assert [h.confidence for h in derived] == ["review"]


def test_every_hit_in_a_lossless_store_is_high():
    class Cache(ListStore):
        lossless_delete = True

    docs = ListStore([Chunk("d1#0", "d1", "E01", "Meeting with Fred Hernandez.")])
    cache = Cache([_cache_entry("c-1", "A: noted", ["d1#0"])], location="list:cache")
    hits = find(FRED, [docs, cache])
    assert {h.location: h.confidence for h in hits} == {"list:test": "review", "list:cache": "high"}


def test_entry_from_unrelated_chunks_is_not_flagged():
    docs = ListStore([Chunk("d1#0", "d1", "E01", "Release notes.")])
    cache = ListStore([_cache_entry("c-1", "A: see wiki", ["d1#0"])], location="list:cache")
    assert find(FRED, [docs, cache]) == []


# ---- benchmark side copies ----


@pytest.fixture
def side(dataset, embedder, tmp_path):
    vectors = QdrantStore.connect(":memory:", collection="side")
    index(vectors, embedder, to_chunks([asdict(d) for d in dataset.documents]))
    return vectors, side_copies.build(dataset, vectors, embedder, tmp_path)


def test_side_copy_ground_truth_is_in_the_records(dataset, side):
    _, sc = side
    log = {c.chunk_id: c for c in sc.query_log.iter_chunks()}
    for a in sc.truth[sc.query_log.location]:
        if a.form == "self_service":
            assert log[a.doc_id].owner_id == a.person_id
        else:
            assert a.surfaces[0] in log[a.doc_id].text
    cache = {c.chunk_id: c for c in sc.cache.iter_chunks()}
    assert len(cache) == len(log)
    for a in sc.truth[sc.cache.location]:
        if a.form != "derived":
            assert a.surfaces[0] in cache[a.doc_id].text


def test_find_on_side_copies(dataset, side):
    vectors, sc = side
    stores = [vectors, *sc.stores]
    with_prov = evaluate_locations(stores, dataset, sc.truth)
    text_only = evaluate_locations(stores, dataset, sc.truth, provenance=False)
    cache = sc.cache.location

    # Files hold the same text as the chunks, so Find does as well there as on the chunks.
    assert with_prov[sc.files.location].recall_any >= 0.9
    # Self-service questions carry no identifier; only the owner tag finds them.
    found, total = with_prov[sc.query_log.location].recall_by_form()["self_service"]
    assert found == total == len(dataset.planted)
    # Provenance is what finds cache entries that never name the person.
    d_found, d_total = with_prov[cache].recall_by_form()["derived"]
    assert d_total > 0 and d_found / d_total >= 0.9
    # It can't do better than Find on the sources: every derived miss comes from a chunk that
    # Find missed for that person.
    missed_docs = {p.person_id: set(p.missed) for p in with_prov[sc.files.location].people}
    sources = {c.chunk_id: c.metadata["derived_from"] for c in sc.cache.iter_chunks()}
    for person in with_prov[cache].people:
        for entry in person.missed:
            truth = {a.doc_id for a in dataset.appearances if a.person_id == person.person_id}
            assert {s.split("#")[0] for s in sources[entry]} & truth <= missed_docs[
                person.person_id
            ]
    assert text_only[cache].recall_by_form()["derived"][0] < d_found
    # No wrong high-confidence hit outside the cache. In the cache every hit is high (013.1),
    # so a namesake's question can be dropped too; that costs a cache miss, nothing more.
    for location, r in with_prov.items():
        if location != cache:
            assert r.fp_high == 0
    assert all(p.found_review == 0 and not p.fp_review for p in with_prov[cache].people)


# ---- CLI ----


def test_find_cli_no_personal_data_by_default(tmp_path, monkeypatch, dataset, embedder):
    store = QdrantStore.connect(":memory:", collection="documents")
    index(store, embedder, to_chunks([asdict(d) for d in dataset.documents]))
    monkeypatch.setattr(cli.QdrantStore, "connect", classmethod(lambda cls, url, c: store))
    p = dataset.planted[0]
    log = tmp_path / "log.jsonl"
    QueryLogStore(log).append(f"Open tickets for {p.email}")

    args = [
        "find",
        "--last-name",
        p.last,
        "--first-name",
        p.first,
        "--email",
        p.email,
        "--customer-id",
        p.person_id,
        "--query-log",
        str(log),
    ]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "HIGH" in result.output and p.email not in result.output

    # T11: the test runner is not a terminal, so printing matches needs --force
    shown = CliRunner().invoke(cli.app, [*args, "--show-matches", "--force"])
    assert p.email in shown.output

    rows = [
        json.loads(line)
        for line in CliRunner().invoke(cli.app, [*args, "--json"]).output.splitlines()
    ]
    assert rows and all("matched_text" not in r for r in rows)


def test_find_cli_needs_an_identifier():
    result = CliRunner().invoke(cli.app, ["find", "--qdrant-url", ":memory:"])
    assert result.exit_code != 0


def test_profile_rejects_first_name_only():
    with pytest.raises(ValueError):
        Profile(first_name="Fred")
