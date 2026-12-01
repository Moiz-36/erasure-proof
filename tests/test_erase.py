"""Erase planning and applying, Verify probes, the full pipeline, and the `erase` CLI."""

from dataclasses import asdict

import pytest
from typer.testing import CliRunner

from benchmark.baselines import STRATEGIES
from benchmark.find_eval import request_profile
from benchmark.measure import measure
from erasure_proof import cli, erase
from erasure_proof.find import find
from erasure_proof.find.hits import Hit
from erasure_proof.ingest import index, to_chunks
from erasure_proof.pipeline import erase_person
from erasure_proof.records import Chunk
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.stores.query_log import QueryLogStore
from erasure_proof.verify import probe_similarity, verify
from tests.test_find import FRED, ListStore

OWNED = "Ticket\nCustomer: Fred Hernandez <fred.hernandez@example.net>\nCharged twice."
MENTION = "Meeting: discussed pricing with F. Hernandez (fred.hernandez@example.net). Budget ok."
NAME_ONLY = "Fred Hernandez called about the renewal."


def store_with(*chunks: Chunk) -> ListStore:
    s = ListStore(list(chunks))
    s.replace_chunks = lambda new, embedder: setattr(
        s, "chunks", [next((n for n in new if n.chunk_id == c.chunk_id), c) for c in s.chunks]
    )
    return s


def _docs():
    return store_with(
        Chunk("d1#0", "d1", "P01", OWNED),
        Chunk("d2#0", "d2", "E01", MENTION),
        Chunk("d3#0", "d3", "E01", NAME_ONLY),
        Chunk("d4#0", "d4", "E01", "Release notes."),
    )


# ---- plan ----


def test_plan_actions():
    docs = _docs()
    p = erase.plan(find(FRED, [docs]))
    actions = {s.chunk_id: (s.action, s.reason) for s in p.steps}
    assert actions == {
        "d1#0": ("delete", "person owns the document"),
        "d2#0": ("redact", "mentions the person"),
    }
    assert {h.chunk_id for h in p.review} == {"d3#0"}  # a name alone is never acted on


def test_owner_tag_deletes_source_file_with_same_doc_id():
    docs = store_with(Chunk("d1#0", "d1", "P01", OWNED))
    files = store_with(Chunk("d1.txt", "d1", None, "Note: Fred Hernandez called."))
    files.location = "list:files"
    p = erase.plan(find(FRED, [docs, files]))
    assert {(s.location, s.action) for s in p.steps} == {
        ("list:test", "delete"),
        ("list:files", "delete"),  # only the name in the file, but the person owns d1
    }


def test_lossless_store_is_invalidated():
    cache = store_with(Chunk("c-1", "c-1", None, "Q: tickets for fred.hernandez@example.net"))
    cache.location = "list:cache"
    p = erase.plan(find(FRED, [cache]), lossless=["list:cache"])
    assert [s.action for s in p.steps] == ["invalidate"]


# ---- redact ----


def test_redact_replaces_spans_with_placeholders():
    hits = find(FRED, [store_with(Chunk("d2#0", "d2", "E01", MENTION))])
    out = erase.redact(MENTION, hits)
    assert out == "Meeting: discussed pricing with [NAME] ([EMAIL]). Budget ok."


def test_redact_refuses_a_changed_text():
    h = Hit("l", "c", "d", "content", "name", "given", (0, 4), "Fred", "high")
    assert erase.redact("Paul called", [h]) is None


def test_apply_deletes_and_redacts(embedder):
    docs = _docs()
    applied = erase.apply(erase.plan(find(FRED, [docs])), [docs], embedder)
    texts = {c.chunk_id: c.text for c in docs.chunks}
    assert "d1#0" not in texts
    assert "fred" not in texts["d2#0"].lower() and "Budget ok." in texts["d2#0"]
    assert texts["d3#0"] == NAME_ONLY  # review: untouched
    assert applied.deleted == [("list:test", "d1#0")]
    assert applied.redacted == [("list:test", "d2#0")]


def test_query_log_redaction(tmp_path, embedder):
    log = QueryLogStore(tmp_path / "log.jsonl")
    log.append("Open tickets for fred.hernandez@example.net")
    erase.apply(erase.plan(find(FRED, [log])), [log], embedder)
    assert [c.text for c in log.iter_chunks()] == ["Open tickets for [EMAIL]"]


# ---- Qdrant: re-embed, verify, pipeline ----


def _qdrant(embedder, chunks, collection="t"):
    s = QdrantStore.connect(":memory:", collection=collection)
    index(s, embedder, chunks)
    return s


def test_redacted_chunk_is_re_embedded(embedder):
    s = _qdrant(embedder, [Chunk("d2#0", "d2", "E01", MENTION)])
    before = s.get_vectors(["d2#0"])["d2#0"]
    erase.apply(erase.plan(find(FRED, [s])), [s], embedder)
    after = s.get_vectors(["d2#0"])["d2#0"]
    assert before != after
    assert after == pytest.approx(embedder.embed([next(s.iter_chunks()).text])[0], abs=1e-6)


def test_similarity_probe_flags_an_untouched_near_copy(embedder):
    copy = "Ticket Customer: Hernandez charged twice."  # surname only: Find skips it (008)
    s = _qdrant(embedder, [Chunk("d1#0", "d1", "P01", OWNED), Chunk("d9#0", "d9", "E01", copy)])
    old = s.get_vectors(["d1#0"])
    s.delete_chunks(["d1#0"])
    probe = probe_similarity(s, old, {"d1#0"}, threshold=0.5)
    assert probe.status == "warn" and "d9#0" in probe.details[0]


def test_verify_fails_while_a_strong_identifier_is_left(embedder):
    s = _qdrant(embedder, [Chunk("d2#0", "d2", "E01", MENTION)])
    v = verify(FRED, [s], s, embedder)
    assert not v.passed and v.probes[0].status == "fail"
    assert "fred" not in " ".join(d for p in v.probes for d in p.details).lower()


def test_pipeline_completes_and_leaves_namesake(embedder):
    decoy = Chunk("x1#0", "x1", "X01", "CRM: Fred Hernandez <fred.h@other.example>")
    s = _qdrant(
        embedder,
        [Chunk("d1#0", "d1", "P01", OWNED), Chunk("d2#0", "d2", "E01", MENTION), decoy],
    )
    run = erase_person(FRED, [s], s, embedder)
    assert run.complete and len(run.rounds) == 1
    left = {c.chunk_id: c.text for c in s.iter_chunks()}
    assert set(left) == {"d2#0", "x1#0"} and left["x1#0"] == decoy.text


def test_tool_beats_both_baselines(dataset, embedder):
    results, info = {}, {}
    for name in ("naive", "keyword", "tool", "tool+review"):
        s = QdrantStore.connect(":memory:", collection="b")
        index(s, embedder, to_chunks([asdict(d) for d in dataset.documents]))
        info[name] = STRATEGIES[name](s, dataset, embedder)
        results[name] = measure(name, s, embedder, dataset)
    naive, keyword = results["naive"], results["keyword"]
    auto, reviewed = results["tool"], results["tool+review"]
    assert info["tool"]["complete"] == info["tool"]["requests"] == len(dataset.planted)
    # On its own the tool leaves name-only mentions for review, but never touches the namesake
    # and never deletes a mention document.
    assert auto.leaked < naive.leaked
    assert auto.decoy_docs_deleted == reviewed.decoy_docs_deleted == 0 < keyword.decoy_docs_deleted
    assert auto.mention_docs_deleted == reviewed.mention_docs_deleted == 0
    # After review it beats both baselines on leaks too.
    assert reviewed.leaked < keyword.leaked < naive.leaked
    assert reviewed.mention_text_kept > keyword.mention_text_kept


# ---- CLI ----


def test_erase_cli_dry_run_changes_nothing(monkeypatch, dataset, embedder, tmp_path):
    s = QdrantStore.connect(":memory:", collection="documents")
    index(s, embedder, to_chunks([asdict(d) for d in dataset.documents]))
    monkeypatch.setattr(cli.QdrantStore, "connect", classmethod(lambda cls, url, c: s))
    before = s.count()
    p = dataset.planted[0]
    args = [
        "erase",
        "--last-name",
        p.last,
        "--first-name",
        p.first,
        "--email",
        p.email,
        "--customer-id",
        p.person_id,
        "--query-log",
        str(tmp_path / "none.jsonl"),
    ]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "Dry run" in result.output and "delete" in result.output
    assert s.count() == before


def test_request_profile_round_trip(dataset):
    assert request_profile(dataset.planted[0]).customer_ids == [dataset.planted[0].person_id]


# ---- regressions from code review (2026-11-26) ----


def test_owned_document_source_file_goes_even_without_a_hit(embedder, tmp_path):
    from erasure_proof.stores.files import SourceFileStore

    docs = _qdrant(embedder, [Chunk("d1#0", "d1", "P01", OWNED)])
    files = SourceFileStore(tmp_path / "src")
    files.write([("d1", "Why was I charged twice? - H."), ("d2", "Unrelated.")])
    run = erase_person(FRED, [docs, files], docs, embedder)
    assert run.complete
    assert [c.doc_id for c in files.iter_chunks()] == ["d2"]


def test_same_file_name_in_two_folders_is_not_one_document(tmp_path):
    from erasure_proof.stores.files import SourceFileStore

    root = tmp_path / "src"
    (root / "tickets").mkdir(parents=True)
    (root / "archive").mkdir()
    (root / "tickets" / "d1.txt").write_text(OWNED, encoding="utf-8")
    (root / "archive" / "d1.txt").write_text(NAME_ONLY, encoding="utf-8")
    files = SourceFileStore(root)
    owner = store_with(Chunk("d1#0", "tickets/d1", "P01", OWNED))
    p = erase.plan(find(FRED, [owner, files]))
    p = erase.extend_to_documents(p, [owner, files])
    acted = {(s.location, s.chunk_id) for s in p.steps}
    assert (files.location, "archive/d1.txt") not in acted  # the namesake's note stays


def test_source_file_redaction_keeps_line_endings(tmp_path, embedder):
    from erasure_proof.stores.files import SourceFileStore

    root = tmp_path / "src"
    root.mkdir()
    (root / "d2.txt").write_bytes(MENTION.replace(". ", ".\n").encode())
    files = SourceFileStore(root)
    erase.apply(erase.plan(find(FRED, [files])), [files], embedder)
    assert b"\r" not in (root / "d2.txt").read_bytes()


def test_answer_repeating_the_question_is_not_a_leak(embedder):
    class Echo:
        def answer(self, question, chunks):
            return f"I have no information about {question}."

    s = _qdrant(embedder, [Chunk("d4#0", "d4", "E01", "Release notes.")])
    v = verify(FRED, [s], s, embedder, generator=Echo())
    retrieval = next(p for p in v.probes if p.name == "retrieval")
    assert retrieval.status != "fail"


def test_phone_only_request_is_still_probed(embedder):
    from erasure_proof.profile import Profile
    from erasure_proof.verify import questions

    assert questions(Profile(phones=["+49 151 2215279"])) == ["+49 151 2215279"]


def test_erase_cli_checks_ollama_before_deleting(monkeypatch, dataset, embedder):
    s = QdrantStore.connect(":memory:", collection="documents")
    index(s, embedder, to_chunks([asdict(d) for d in dataset.documents]))
    monkeypatch.setattr(cli.QdrantStore, "connect", classmethod(lambda cls, url, c: s))
    before = s.count()
    p = dataset.planted[0]
    result = CliRunner().invoke(
        cli.app,
        [
            "erase",
            "--email",
            p.email,
            "--apply",
            "--ticket",
            "DSR-1",
            "--answers",
            "--ollama-url",
            "http://127.0.0.1:9",
        ],
    )
    assert result.exit_code != 0 and "Ollama" in result.output
    assert s.count() == before


# ---- near-copies (014.1): redact, ask "delete the whole document?", keep by default ----

FORWARD = "Fwd:\n" + OWNED


def _with_forward(embedder, collection="t"):
    return _qdrant(
        embedder,
        [
            Chunk("d1#0", "d1", "P01", OWNED),
            Chunk("f1#0", "f1", "E01", FORWARD),
            Chunk("d2#0", "d2", "E01", MENTION),
        ],
        collection,
    )


def test_forward_is_redacted_and_kept_when_nobody_answers(embedder):
    s = _with_forward(embedder)
    run = erase_person(FRED, [s], s, embedder)
    assert [q.chunk_id for q in run.open_questions] == ["f1#0"]  # the meeting note isn't asked
    left = {c.chunk_id: c.text for c in s.iter_chunks()}
    assert "f1#0" in left and "fred" not in left["f1#0"].lower()


def test_forward_is_deleted_when_the_human_says_yes(embedder):
    s = _with_forward(embedder)
    asked = []
    run = erase_person(FRED, [s], s, embedder, ask_delete=lambda q: asked.append(q) or True)
    assert [q.chunk_id for q in asked] == ["f1#0"]
    assert {c.chunk_id for c in s.iter_chunks()} == {"d2#0"}
    assert run.open_questions == [] and run.complete


def test_dry_run_shows_the_question(monkeypatch, embedder):
    s = _with_forward(embedder, "documents")
    monkeypatch.setattr(cli.QdrantStore, "connect", classmethod(lambda cls, url, c: s))
    out = (
        CliRunner()
        .invoke(cli.app, ["erase", "--email", "fred.hernandez@example.net", "--customer-id", "P01"])
        .output
    )
    assert "ask" in out and "f1#0" in out and "delete the whole document?" in out
