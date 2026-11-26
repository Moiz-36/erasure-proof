from benchmark.baselines import STRATEGIES
from benchmark.measure import measure


def run(name, store, embedder, dataset):
    STRATEGIES[name](store, dataset, embedder)
    return measure(name, store, embedder, dataset)


def test_no_delete_leaks_everything(store, embedder, dataset):
    r = run("none", store, embedder, dataset)
    assert r.leaked == r.appearances == 35


def test_naive_leaves_mentions_and_copies(store, embedder, dataset):
    r = run("naive", store, embedder, dataset)
    roles = {}
    for p in r.people:
        for role, n in p.leaked_by_role.items():
            roles[role] = roles.get(role, 0) + n
    assert "owner" not in roles
    assert roles["mention"] == 15  # naive never touches other people's documents
    assert roles["near_duplicate"] == 5
    assert r.decoy_docs_deleted == 0


def test_keyword_leaks_less_but_deletes_the_decoy(store, embedder, dataset):
    r = run("keyword", store, embedder, dataset)
    assert r.leaked < 20  # strictly better than naive
    assert r.decoy_docs_deleted == 1  # same name, different person: a precision failure
