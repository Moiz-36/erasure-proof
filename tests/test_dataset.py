from benchmark.dataset import Dataset, Generator, ascii_fold


def test_generation_is_deterministic():
    a = Generator(seed=3).generate()
    b = Generator(seed=3).generate()
    assert [d.text for d in a.documents] == [d.text for d in b.documents]


def test_counts(dataset):
    assert len(dataset.documents) == 50
    assert len(dataset.planted) == 5
    roles = [a.role for a in dataset.appearances]
    assert roles.count("owner") == 15
    assert roles.count("mention") == 15
    assert roles.count("near_duplicate") == 5
    assert roles.count("decoy") == 1


def test_every_surface_is_in_its_document(dataset):
    texts = {d.doc_id: d.text for d in dataset.documents}
    for a in dataset.appearances:
        assert a.surfaces
        for s in a.surfaces:
            assert s in texts[a.doc_id]


def test_ground_truth_is_complete(dataset):
    """No planted person's contact details appear in a document the ground truth doesn't list."""
    listed = {(a.doc_id, a.person_id) for a in dataset.appearances}
    for p in dataset.people:
        for d in dataset.documents:
            if any(s in d.text for s in p.unique_identifiers()):
                assert (d.doc_id, p.person_id) in listed, (p.person_id, d.doc_id)


def test_decoy_shares_name_but_nothing_else(dataset):
    decoy = next(p for p in dataset.people if p.is_decoy)
    twin = dataset.planted[0]
    assert decoy.full == twin.full
    assert not set(decoy.unique_identifiers()) & set(twin.unique_identifiers())


def test_owner_metadata_matches_ground_truth(dataset):
    owners = {d.doc_id: d.owner_id for d in dataset.documents}
    for a in dataset.appearances:
        if a.role in ("owner", "decoy"):
            assert owners[a.doc_id] == a.person_id
        else:
            assert owners[a.doc_id] != a.person_id


def test_save_and_load_round_trip(dataset, tmp_path):
    dataset.save(tmp_path)
    loaded = Dataset.load(tmp_path)
    assert loaded.documents == dataset.documents
    assert loaded.appearances == dataset.appearances
    assert loaded.people == dataset.people


def test_ascii_fold():
    assert ascii_fold("Jürgen Groß") == "Juergen Gross"
    assert ascii_fold("Zoë") == "Zoe"
