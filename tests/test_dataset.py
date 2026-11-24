from benchmark.dataset import Dataset, Generator, ascii_fold, mask, unmask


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


# ---- hard forms and paraphrasing ----


def test_hard_forms_are_in_ground_truth_and_text():
    ds = Generator(seed=7).generate(n_people=30, n_docs=300, n_decoys=3)
    texts = {d.doc_id: d.text for d in ds.documents}
    forms = {a.form for a in ds.appearances}
    assert {"standard", "typo", "surname_only"} <= forms
    for a in ds.appearances:
        assert all(s in texts[a.doc_id] for s in a.surfaces)
    assert sum(a.role == "decoy" for a in ds.appearances) == 3


def test_mask_longest_first_and_round_trip():
    text = "Herr Schmidt (anna@x.de) and Schmidt again"
    masked, mapping = mask(text, {"Schmidt", "Herr Schmidt", "anna@x.de"})
    assert "Herr" not in masked and "Schmidt" not in masked
    assert unmask(masked, mapping) == text


def test_unmask_rejects_dropped_or_invented_tokens():
    _, mapping = mask("A: Anna Schmidt, B: anna@x.de", {"Anna Schmidt", "anna@x.de"})
    assert unmask("A: ⟦0⟧ only", mapping) is None
    assert unmask("⟦0⟧ ⟦1⟧ ⟦7⟧", mapping) is None
    assert unmask("   ", mapping) is None
    assert unmask("⟦1⟧ wrote to ⟦0⟧ and ⟦0⟧", mapping) is not None  # repeats are fine


class UpperParaphraser:
    """Rewrites the prose (upper-cases it) but keeps tokens; fails on every third document."""

    def __init__(self):
        self.n = 0

    def paraphrase(self, masked_text, lang):
        self.n += 1
        if self.n % 3 == 0:
            return "token-less nonsense"
        return "REWRITTEN:\n" + masked_text.upper()


def test_paraphrased_dataset_keeps_exact_ground_truth():
    gen = Generator(seed=7)
    ds = gen.generate(paraphraser=UpperParaphraser())
    texts = {d.doc_id: d.text for d in ds.documents}
    assert gen.paraphrase_stats["paraphrased"] > 0 and gen.paraphrase_stats["kept_template"] > 0
    assert any(t.startswith("REWRITTEN") for t in texts.values())
    for a in ds.appearances:
        assert all(s in texts[a.doc_id] for s in a.surfaces)
    # identifiers survive byte-for-byte even though the prose was upper-cased
    for p in ds.planted:
        assert any(p.email in t for t in texts.values())
    # forwards still contain their original ticket
    by_type = {}
    for d in ds.documents:
        by_type.setdefault(d.doc_type, []).append(d.text)
    for fwd in by_type["forward"]:
        body = fwd.split("\n\n", 1)[1]
        assert body in by_type["ticket"]
