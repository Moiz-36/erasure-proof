from erasure_proof.records import Chunk


def test_index_and_scan_everything(store, dataset):
    assert store.count() == len(dataset.documents)
    assert {c.doc_id for c in store.iter_chunks()} == {d.doc_id for d in dataset.documents}


def test_delete_by_owner_removes_only_that_owner(store, dataset):
    owner = dataset.planted[0].person_id
    expected = sum(d.owner_id == owner for d in dataset.documents)

    assert store.delete_by_owner(owner) == expected
    remaining = list(store.iter_chunks())
    assert len(remaining) == len(dataset.documents) - expected
    assert all(c.owner_id != owner for c in remaining)


def test_delete_chunks(store):
    first = next(store.iter_chunks())
    store.delete_chunks([first.chunk_id])
    assert first.chunk_id not in {c.chunk_id for c in store.iter_chunks()}


def test_search_returns_chunks_with_payload(store, embedder, dataset):
    doc = dataset.documents[0]
    hits = store.search(embedder.embed([doc.text])[0], k=3)
    assert hits[0][0].doc_id == doc.doc_id
    assert hits[0][0].text == doc.text
    assert "lang" in hits[0][0].metadata


def test_chunk_payload_round_trip():
    c = Chunk("d#0", "d", None, "text", {"lang": "de"})
    assert Chunk.from_payload(c.to_payload()) == c
