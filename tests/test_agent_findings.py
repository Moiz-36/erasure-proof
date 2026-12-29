"""The code-tester review (2026-12-28, main at e523707): one or more tests per finding.

"A" numbers match the review's report. All people are made up.
"""

import contextlib
import json
import os
import subprocess
import sys
from datetime import date
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models
from typer.testing import CliRunner

from erasure_proof import cli, doctor, report
from erasure_proof.errors import ErasureProofError
from erasure_proof.find import find
from erasure_proof.find.content import find_in_text
from erasure_proof.ingest import index
from erasure_proof.pipeline import erase_person
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk
from erasure_proof.rescreen import rescreen
from erasure_proof.stores.files import SourceFileStore
from erasure_proof.stores.qdrant import QdrantStore, point_id
from erasure_proof.stores.query_log import QueryLogStore
from erasure_proof.stores.semantic_cache import SemanticCache
from erasure_proof.suppress import SuppressionList, screen

EMAIL = "fred.hernandez@example.net"
IBAN = "DE67356200430123456789"
PHONE = "0151 2215279"
FRED = Profile(
    first_name="Fred",
    last_name="Hernandez",
    emails=[EMAIL],
    phones=[PHONE],
    ibans=[IBAN],
    customer_ids=["P01"],
)
OWNED = Chunk("t1#0", "t1", "P01", "The parcel arrived broken.")
OTHER = Chunk("t2#0", "t2", "P02", "Quarterly invoice question, answered on Monday.")


def _docs(embedder, *chunks: Chunk) -> QdrantStore:
    s = QdrantStore.connect(":memory:", collection="documents")
    s.recreate(embedder.dim)
    s.upsert(chunks, embedder.embed([c.text for c in chunks]))
    return s


def _payloads(store: QdrantStore) -> list[dict]:
    """Read past the tool's own Find."""
    return [p.payload for p in store.client.scroll(store.collection, limit=1000)[0]]


@pytest.fixture
def run_cli(monkeypatch, embedder, tmp_path):
    """`erase --apply` on an in-memory Qdrant that holds `store`."""
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda: embedder)
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    monkeypatch.delenv("ERASURE_PROOF_CONTENT_KEY", raising=False)

    def run(store, *who, extra=(), stdin=None):
        monkeypatch.setattr(QdrantStore, "connect", classmethod(lambda cls, url=None, c="": store))
        (tmp_path / "src").mkdir(exist_ok=True)
        args = ["erase", *who, "--apply", "--ticket", "T-1", "--sources", str(tmp_path / "src")]
        args += ["--query-log", str(tmp_path / "log.jsonl"), "--report-dir", str(tmp_path / "r")]
        args += ["--suppression", str(tmp_path / "s.jsonl"), *extra]
        return CliRunner().invoke(cli.app, args, input=stdin)

    return run


def _statuses(tmp_path) -> list[str]:
    paths = (tmp_path / "r").glob("*.jsonl")
    return [
        json.loads(p.read_text(encoding="utf-8").splitlines()[-1])["data"]["status"] for p in paths
    ]


# ---- A1: ordinary text that Find can't read, reported as complete ------------------------------


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        pytest.param(f"Transfer IBAN={IBAN} today", IBAN, id="IBAN=DE read as quoted-printable"),
        pytest.param("form phone=01512215279 sent", "01512215279", id="phone=01 read the same way"),
        pytest.param(f"Reach him\u2014{EMAIL}\u2014any time", EMAIL, id="em dash, no spaces"),
    ],
)
def test_A1_an_identifier_in_ordinary_text_is_not_reported_gone(embedder, text, secret):
    q = _docs(embedder, OWNED, OTHER, Chunk("m#0", "m", None, text))
    run = erase_person(FRED, [q], q, embedder)
    left = any(secret in p["text"] for p in _payloads(q))
    assert not (left and report.status(run) == "complete")


def test_A1_a_url_encoded_email_is_not_reported_gone(embedder):
    who = Profile(emails=["fhz82@example.net"], customer_ids=["P01"])
    q = _docs(embedder, OWNED, OTHER, Chunk("m#0", "m", None, "crm/?q=fhz82%40example.net"))
    run = erase_person(who, [q], q, embedder)
    left = any("fhz82" in p["text"] for p in _payloads(q))
    assert not (left and report.status(run) == "complete")


@pytest.mark.parametrize("escape", [r"\n", r"\t"])
def test_A1_a_line_break_in_a_json_source_hides_what_follows(run_cli, embedder, tmp_path, escape):
    (tmp_path / "src").mkdir()
    f = tmp_path / "src" / "tickets.json"
    f.write_text(f'{{"body": "Contact:{escape}{EMAIL}"}}', encoding="utf-8")
    out = run_cli(_docs(embedder, OWNED, OTHER), "--email", EMAIL, "--customer-id", "P01")
    assert out.exit_code == 0, out.output
    left = f.exists() and EMAIL in f.read_text(encoding="utf-8")
    assert not (left and _statuses(tmp_path) == ["complete"])


@pytest.mark.parametrize(
    "text",
    [
        rf"C:\new\{EMAIL}",  # a Windows path, not an escape
        rf"{{\"a\": \"x\\n{EMAIL}\"}}",  # JSON inside JSON
        f"tel=%2B491512215279&iban={IBAN}",
        f"a%3Dfred.hernandez%40example.net&code=AB{IBAN}",
        f"von \u2013{EMAIL}\u2013 an",
    ],
)
def test_A1_every_reading_of_an_escape_is_searched(text):
    strong = [m for m in find_in_text(text, FRED) if m.variant.strength == "strong"]
    assert strong and all(text[m.start : m.end] == m.text for m in strong)


def test_A1_a_long_dash_still_joins_a_double_name():
    who = Profile(first_name="Hans-Rainer", last_name="Lang")
    assert find_in_text("Herr Hans\u2013Rainer Lang rief an", who)


def test_A1_a_long_dash_does_not_join_two_words_into_an_initial():
    assert find_in_text("Abteilung F\u2014Hernandez hat angerufen", FRED) == []


def test_A1_the_upload_gate_reads_the_same_escapes(monkeypatch, tmp_path):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    texts = [
        f"IBAN={IBAN}",
        f"him\u2014{EMAIL}\u2014now",
        rf"Contact:\n{EMAIL}",
        "phone=01512215279",
    ]
    s = screen([Chunk(f"n#{i}", f"n{i}", None, t) for i, t in enumerate(texts)], sl.gates())
    assert s.redacted == ["n#0", "n#1", "n#2", "n#3"]


def test_A2_a_utf16_source_file_is_not_called_scanned(embedder, tmp_path):
    f = tmp_path / "export.txt"
    f.write_text(f"Customer {EMAIL}", encoding="utf-16")  # Notepad's "Unicode", Excel's too
    q, files = _docs(embedder, OWNED, OTHER), SourceFileStore(tmp_path)
    run = erase_person(FRED, [q, files], q, embedder)
    left = f.exists() and EMAIL in f.read_text(encoding="utf-16")
    assert not (left and report.status(run) == "complete")


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be", "utf-32-le"])
def test_A2_a_unicode_file_is_redacted_in_its_own_encoding(tmp_path, embedder, encoding):
    f = tmp_path / "export.txt"
    f.write_bytes(f"\ufeffKunde {EMAIL}\r\nMüller".encode(encoding))
    q, files = _docs(embedder, OWNED, OTHER), SourceFileStore(tmp_path)
    run = erase_person(FRED, [q, files], q, embedder)
    assert f.read_bytes() == "\ufeffKunde [EMAIL]\r\nMüller".encode(encoding)
    assert report.status(run) == "complete"


@pytest.mark.parametrize("data", [EMAIL.encode("utf-16-le"), b"\xff\xfe\x00\xd8a"])
def test_A2_a_file_in_an_unknown_encoding_is_listed(tmp_path, data):
    (tmp_path / "x.txt").write_bytes(data)
    files = SourceFileStore(tmp_path)
    list(files.iter_chunks())
    assert "x.txt" in files.unscanned


def test_A3_other_fields_of_a_query_log_row_are_searched(embedder, tmp_path):
    log = tmp_path / "log.jsonl"
    row = {"id": "q-1", "user_id": None, "query": "Where is my parcel?", "email": EMAIL}
    log.write_text(json.dumps(row) + "\n", encoding="utf-8")
    q = _docs(embedder, OWNED, OTHER)
    run = erase_person(FRED, [q, QueryLogStore(log)], q, embedder)
    assert not (EMAIL in log.read_text(encoding="utf-8") and report.status(run) == "complete")


def test_A3_only_the_identifier_in_the_other_field_changes(embedder, tmp_path):
    log = tmp_path / "log.jsonl"
    row = {"id": "q-1", "query": "Hi", "meta": {"mail": EMAIL, "n": 3}, "ok": True}
    log.write_text(json.dumps(row) + "\n", encoding="utf-8")
    q = _docs(embedder, OWNED, OTHER)
    erase_person(FRED, [q, QueryLogStore(log)], q, embedder)
    assert json.loads(log.read_text(encoding="utf-8")) == row | {
        "meta": {"mail": "[EMAIL]", "n": 3}
    }


def test_A4_a_cached_answer_outlives_a_re_index_and_then_the_erasure(embedder):
    q = _docs(embedder, OWNED, OTHER)
    cache = SemanticCache(q.client, derived_location=q.location)
    cache.recreate(embedder.dim)
    cache.put("c-1", "why?", embedder.embed(["why?"])[0], "It arrived broken.", ["t1#0"])
    # The owner's t1 has been replaced by t9 in the source system since that answer.
    index(q, embedder, [Chunk("t9#0", "t9", "P01", "A new ticket."), OTHER])
    run = erase_person(FRED, [q, cache], q, embedder)
    assert not (cache.count() and report.status(run) == "complete")


def test_A4_an_answer_whose_sources_are_all_there_is_kept(embedder):
    q = _docs(embedder, OWNED, OTHER)
    cache = SemanticCache(q.client, derived_location=q.location)
    cache.recreate(embedder.dim)
    cache.put("c-1", "invoice?", embedder.embed(["invoice?"])[0], "On Monday.", ["t2#0"])
    cache.put("c-2", "hello?", embedder.embed(["hello?"])[0], "Hello.", [])
    erase_person(FRED, [q, cache], q, embedder)
    assert {c.chunk_id for c in cache.iter_chunks()} == {"c-1", "c-2"}


# ---- A5, A6: a finished run for the wrong identifiers ------------------------------------------


def _die_on_nth_find(monkeypatch, n):
    from erasure_proof import pipeline

    real, calls = pipeline.find, []

    def find(*a, **k):
        calls.append(1)
        if len(calls) == n:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(pipeline, "find", find)


def _stop_after_first_delete(monkeypatch, store):
    real = store.delete_chunks

    def die(ids):
        real(ids)
        raise KeyboardInterrupt

    monkeypatch.setattr(store, "delete_chunks", die)


TYPO = ["--email", "fred.hernandes@example.net", "--phone", PHONE]
RIGHT = ["--email", EMAIL, "--phone", PHONE]


def _typo_dies_first_then_the_right_run_dies_halfway(run_cli, monkeypatch, q):
    with monkeypatch.context() as m:
        _die_on_nth_find(m, 1)  # before anything changes
        run_cli(q, *TYPO)
    with monkeypatch.context() as m:
        _stop_after_first_delete(m, q)
        out = run_cli(q, *RIGHT, "--customer-id", "P01")
    assert out.exit_code == 2, out.output


@pytest.fixture
def two_traces(embedder):
    return _docs(
        embedder,
        OWNED,
        OTHER,
        Chunk("a#0", "a", None, f"Call {PHONE} back"),
        Chunk("b#0", "b", None, f"Write to {EMAIL}"),
    )


def test_A5_the_run_that_changed_something_can_be_finished(
    run_cli, monkeypatch, two_traces, tmp_path
):
    _typo_dies_first_then_the_right_run_dies_halfway(run_cli, monkeypatch, two_traces)
    out = run_cli(two_traces, *RIGHT, "--customer-id", "P01")
    assert out.exit_code == 0, out.output


def test_A5_a_mistyped_request_cannot_finish_it(run_cli, monkeypatch, two_traces, tmp_path):
    with monkeypatch.context() as m:
        _die_on_nth_find(m, 1)
        run_cli(two_traces, *TYPO)
    real = two_traces.replace_chunks

    def only_the_phone(chunks, embedder):
        real([c for c in chunks if c.chunk_id == "a#0"], embedder)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(two_traces, "replace_chunks", only_the_phone)
        out = run_cli(two_traces, *RIGHT)
    assert out.exit_code == 2, out.output
    run_cli(two_traces, *TYPO)  # matches nothing now; on a new ticket this is "nothing found"
    left = any(EMAIL in p["text"] for p in _payloads(two_traces))
    assert not (left and "complete" in _statuses(tmp_path))


def test_A6_without_a_key_someone_elses_request_cannot_finish_a_run(
    run_cli, monkeypatch, two_traces, tmp_path
):
    with monkeypatch.context() as m:
        _stop_after_first_delete(m, two_traces)
        run_cli(two_traces, *RIGHT, "--customer-id", "P01", extra=["--no-suppress"])
    run_cli(two_traces, "--email", "nobody@example.org", extra=["--no-suppress"])
    left = any(EMAIL in p["text"] for p in _payloads(two_traces))
    assert not (left and "complete" in _statuses(tmp_path))


def test_A6_the_refusal_says_how_to_go_on(run_cli, monkeypatch, two_traces, tmp_path):
    with monkeypatch.context() as m:
        _stop_after_first_delete(m, two_traces)
        run_cli(two_traces, *RIGHT, "--customer-id", "P01", extra=["--no-suppress"])
    out = run_cli(two_traces, *RIGHT, "--customer-id", "P01", extra=["--no-suppress"])
    assert out.exit_code != 0 and "new ticket" in " ".join(out.output.split())
    out = run_cli(two_traces, *RIGHT, extra=["--no-suppress", "--ticket", "T-2"])
    assert out.exit_code == 0 and _statuses(tmp_path) == ["complete"], out.output


def test_the_journal_is_on_disk_before_the_first_change(monkeypatch, tmp_path):
    order = []
    fsync, swap = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (order.append("fsync"), fsync(fd)))
    monkeypatch.setattr(os, "replace", lambda a, b: (order.append("replace"), swap(a, b)))
    report.begin_journal(tmp_path, "T-1")
    report.mark_changed(tmp_path, "T-1")
    assert order == ["fsync", "replace"] * 2


# ---- A7-A10: someone else's data ---------------------------------------------------------------


def _foreign(embedder, *payloads: dict) -> QdrantStore:
    """A collection another tool filled, whose chunk IDs count from 0 in every document."""
    s = QdrantStore.connect(":memory:", collection="documents")
    s.recreate(embedder.dim)
    vectors = embedder.embed([p["text"] for p in payloads])
    s.client.upsert(
        "documents",
        points=[
            models.PointStruct(id=i, vector=v, payload=p)
            for i, (p, v) in enumerate(zip(payloads, vectors, strict=True), 1)
        ],
    )
    return s


def test_A7_a_chunk_id_used_in_every_document_deletes_only_the_persons(embedder):
    q = _foreign(
        embedder,
        *(
            {"chunk_id": "0", "doc_id": f"d{i}", "owner_id": f"P{i:02}", "text": f"Ticket {i}"}
            for i in range(1, 6)
        ),
    )
    try:
        erase_person(FRED, [q], q, embedder)
    except Exception:  # noqa: BLE001 - refusing such a collection before a change is fine too
        assert len(_payloads(q)) == 5
        return
    assert {p["owner_id"] for p in _payloads(q)} == {"P02", "P03", "P04", "P05"}


def test_A7_a_redaction_does_not_copy_one_document_over_another(embedder):
    q = _foreign(
        embedder,
        {"chunk_id": "0", "doc_id": "d1", "owner_id": None, "text": f"Write to {EMAIL} today"},
        {"chunk_id": "0", "doc_id": "d2", "owner_id": "P02", "text": "Anna's own ticket"},
    )
    with contextlib.suppress(Exception):  # as above
        erase_person(FRED, [q], q, embedder)
    assert "Anna's own ticket" in {p["text"] for p in _payloads(q)}


def test_A7_a_repeated_log_id_deletes_only_the_persons_row(embedder, tmp_path):
    log = QueryLogStore(tmp_path / "log.jsonl")
    log.append("Why was I charged twice?", "P01", entry_id="session-1")
    log.append("Opening hours?", "P02", entry_id="session-1")
    q = _docs(embedder, OWNED, OTHER)
    erase_person(FRED, [q, log], q, embedder)
    assert "Opening hours?" in log.path.read_text(encoding="utf-8")


def test_A7_a_redacted_point_keeps_its_own_id_and_owner(embedder):
    q = _foreign(
        embedder,
        {"chunk_id": "0", "doc_id": "d1", "owner_id": 77, "text": f"Write to {EMAIL} today"},
        {"chunk_id": "0", "doc_id": "d2", "owner_id": "", "text": f"Call {PHONE}"},
    )
    run = erase_person(FRED, [q], q, embedder)
    assert report.status(run) == "complete"
    assert [(p["chunk_id"], p["owner_id"], p["text"]) for p in _payloads(q)] == [
        ("0", 77, "Write to [EMAIL] today"),
        ("0", "", "Call [PHONE]"),
    ]


def test_A7_the_report_tells_records_with_one_chunk_id_apart(embedder):
    q = _foreign(
        embedder,
        {"chunk_id": "0", "doc_id": "d1", "owner_id": "P01", "text": "one"},
        {"chunk_id": "0", "doc_id": "d2", "owner_id": "P01", "text": "two"},
        {"chunk_id": "0", "doc_id": "d3", "owner_id": "P02", "text": "three"},
    )
    run = erase_person(FRED, [q], q, embedder)
    r = report.from_run(run, FRED, "T-1", vectors_location=q.location)
    done = [e["data"] for e in r.entries if e["type"] == "action"]
    assert [(d["chunk_id"], d["point_id"]) for d in done] == [("0", "1"), ("0", "2")]


def test_A7_an_answer_that_cites_a_repeated_id_is_dropped(embedder):
    q = _foreign(
        embedder,
        {"chunk_id": "0", "doc_id": "d1", "owner_id": "P01", "text": "It broke."},
        {"chunk_id": "0", "doc_id": "d2", "owner_id": "P02", "text": "All fine."},
    )
    cache = SemanticCache(q.client, derived_location=q.location)
    cache.recreate(embedder.dim)
    cache.put("c-1", "why?", embedder.embed(["why?"])[0], "It broke.", ["0"])
    erase_person(FRED, [q, cache], q, embedder)
    assert cache.count() == 0


def test_A7_the_share_guard_counts_records_not_ids(run_cli, embedder):
    """31 records of 40 are far over the limit, though they have one chunk ID between them."""
    q = _foreign(
        embedder,
        *(
            {"chunk_id": "0", "doc_id": f"d{i}", "owner_id": "P01" if i < 31 else "P02"}
            | {"text": f"Ticket {i}"}
            for i in range(40)
        ),
    )
    out = run_cli(q, "--customer-id", "P01")
    assert out.exit_code != 0 and len(_payloads(q)) == 40


def test_A7_a_question_logged_meanwhile_under_the_same_id_is_kept(tmp_path):
    log = QueryLogStore(tmp_path / "log.jsonl")
    log.append("Why was I charged twice?", "P01", entry_id="session-1")
    (hit,) = [c.chunk_id for c in log.iter_chunks()]
    log.append("Opening hours?", "P02", entry_id="session-1")
    log.delete_chunks([hit])
    assert "Opening hours?" in log.path.read_text(encoding="utf-8")


def test_A8_a_longer_domain_is_another_persons_address(embedder):
    text = "Mr. Hernandez uses fred.hernandez@example.net.br for his shop"
    q = _docs(embedder, OWNED, OTHER, Chunk("x#0", "x", "P77", text))
    erase_person(FRED, [q], q, embedder)
    assert text in {p["text"] for p in _payloads(q)}


@pytest.mark.parametrize(
    ("after", "his"),
    [(".", True), (".Danke", True), (".txt", True), (".thanks", True), (".com", False)]
    + [(".br", False), (".BR", False), (".example.org", False), (".br.", False)],
)
def test_A8_only_what_looks_like_a_domain_makes_the_address_longer(
    monkeypatch, tmp_path, after, his
):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    text = f"Mail {EMAIL}{after}"
    assert bool(find_in_text(text, FRED)) is his
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    assert bool(screen([Chunk("n#0", "n", None, text)], sl.gates()).redacted) is his


@pytest.mark.parametrize(
    ("given", "text", "his"),
    [
        ("1234", "Kunde 1234.", True),
        ("1234", "Kunden 1234,5678", True),
        ("1234", "Summe 1234,56 EUR", False),
        ("1234", "Summe 1234.50 EUR", False),
        ("1234", "am 12-34", False),
        ("2024/15", "Kunde 2024/15 rief an", True),
        ("2024/15", "Kunde 2024-15 rief an", True),
        ("2024/15", "Kunde 20 24 15", False),
        ("P01", "Kunde P.01 rief an", True),
    ],
)
def test_A9_an_all_digit_id_is_not_put_together_from_other_numbers(given, text, his):
    assert bool(find_in_text(text, Profile(customer_ids=[given]))) is his


def test_A9_a_price_is_not_a_customer_id(embedder):
    who = Profile(customer_ids=["1234"])
    text = "Invoice for Anna: total 12.34 EUR"
    q = _docs(embedder, Chunk("t1#0", "t1", "1234", "Broken parcel."), Chunk("x", "x", "P2", text))
    erase_person(who, [q], q, embedder)
    assert text in {p["text"] for p in _payloads(q)}


def test_A10_rescreen_does_not_delete_a_record_that_only_mentions_people(
    monkeypatch, embedder, tmp_path
):
    """At upload "keep it out" loses nothing. In a live collection the same rule deletes."""
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    # One person who asked twice, the second time with both first names.
    sl.add(Profile(first_name="Peter", last_name="Lang", emails=["p.lang@example.org"]))
    sl.add(Profile(first_name="Hans Peter", last_name="Lang", emails=["p.lang@example.org"]))
    text = "Anna's ticket. She was referred by Hans Peter Lang, p.lang@example.org."
    q = _docs(embedder, Chunk("x#0", "x", "P02", text))
    rescreen(q, embedder, sl.gates(), apply=True)
    assert [p["owner_id"] for p in _payloads(q)] == ["P02"]


def test_A10_the_upload_gate_still_keeps_an_overlap_out(monkeypatch, tmp_path):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(Profile(first_name="Peter", last_name="Lang", emails=["p.lang@example.org"]))
    sl.add(Profile(first_name="Hans Peter", last_name="Lang", emails=["p.lang@example.org"]))
    text = "Referred by Hans Peter Lang, p.lang@example.org."
    assert screen([Chunk("x#0", "x", "P02", text)], sl.gates()).blocked == ["x#0"]


def test_A10_rescreen_redacts_the_whole_overlap(monkeypatch, embedder, tmp_path):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(Profile(first_name="Peter", last_name="Lang", emails=["p.lang@example.org"]))
    sl.add(Profile(first_name="Hans Peter", last_name="Lang", emails=["p.lang@example.org"]))
    text = "Referred by Hans Peter Lang, p.lang@example.org."
    q = _docs(embedder, Chunk("x#0", "x", "P02", text))
    rescreen(q, embedder, sl.gates(), apply=True)
    assert [p["text"] for p in _payloads(q)] == ["Referred by [NAME], [EMAIL]."]


# ---- A11, A12: the report ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "fred_hernandez.txt",
        "fred-hernandez.txt",
        "FredHernandez.txt",
        "fredhernandez2024.txt",
        "HERNANDEZ_Fred_2024-11.txt",
        "fred.hernandez@example.net.md",
    ],
)
def test_A11_a_name_in_a_file_name_stays_out_of_the_report(embedder, tmp_path, name):
    (tmp_path / name).write_text(f"Write to {EMAIL}", encoding="utf-8")
    q, files = _docs(embedder, OWNED, OTHER), SourceFileStore(tmp_path)
    run = erase_person(FRED, [q, files], q, embedder)
    r = report.from_run(run, FRED, "T-1", vectors_location=q.location)
    assert name not in report.canonical(r.entries)


def test_A11_other_file_names_stay_readable(embedder, tmp_path):
    (tmp_path / "Freddy_Hernandezstrasse.txt").write_text(f"Write to {EMAIL}", encoding="utf-8")
    q, files = _docs(embedder, OWNED, OTHER), SourceFileStore(tmp_path)
    run = erase_person(FRED, [q, files], q, embedder)
    r = report.from_run(run, FRED, "T-1", vectors_location=q.location)
    assert "Freddy_Hernandezstrasse.txt" in report.canonical(r.entries)


def test_A11_a_name_in_an_unread_files_name_is_masked_in_a_log(run_cli, embedder, tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "fred_hernandez.pdf").write_bytes(b"%PDF")
    who = [*RIGHT, "--first-name", "Fred", "--last-name", "Hernandez"]
    out = run_cli(_docs(embedder, OWNED, OTHER), "--customer-id", "P01", *who)
    assert "NOT SCANNED" in out.output and "hernandez" not in out.output


@pytest.mark.parametrize("cid", ["100", "2026", "256"])
def test_A12_a_number_the_report_makes_itself_is_not_the_customer(embedder, cid):
    who = Profile(customer_ids=[cid])
    q = _docs(embedder, *(Chunk(f"t{i}#0", f"t{i}", cid, "Broken.") for i in range(100)), OTHER)
    run = erase_person(who, [q], q, embedder)
    r = report.from_run(run, who, "T-1", vectors_location=q.location, received=date(2026, 12, 1))
    assert r.closed


def test_A12_a_customer_id_used_as_a_point_id_is_not_written(embedder):
    who = Profile(customer_ids=["4711"])
    q = QdrantStore.connect(":memory:", collection="documents")
    q.recreate(embedder.dim)
    payload = {"chunk_id": "a", "doc_id": "a", "owner_id": "4711", "text": "Broken."}
    q.client.upsert(
        "documents", [models.PointStruct(id=4711, vector=[0.1] * embedder.dim, payload=payload)]
    )
    run = erase_person(who, [q], q, embedder)
    r = report.from_run(run, who, "T-1", vectors_location=q.location)
    assert "4711" not in report.canonical([e["data"] for e in r.entries])


def test_A12_a_refused_report_exits_2_because_records_changed(
    run_cli, monkeypatch, embedder, tmp_path
):
    def refuse(*a, **k):
        raise report.ReportError("refused")

    monkeypatch.setattr(report, "from_run", refuse)
    out = run_cli(_docs(embedder, OWNED, OTHER), "--customer-id", "P01")
    assert out.exit_code == 2, out.output


def test_A12_a_customer_id_that_is_also_in_a_point_id_still_gets_a_report(
    run_cli, embedder, tmp_path
):
    # A third group of a UUID: four characters, all digits for this document.
    doc, cid = next(
        (f"doc-{i}", part)
        for i in range(10_000)
        if (part := point_id(f"doc-{i}#0").split("-")[2]).isdigit() and part not in f"doc-{i}"
    )
    q = _docs(embedder, Chunk(f"{doc}#0", doc, cid, "Broken parcel."), OTHER)
    out = run_cli(q, "--customer-id", cid)
    assert len(_payloads(q)) == 1  # the erasure itself ran
    assert _statuses(tmp_path) == ["complete"], out.output


# ---- A13, A14: re-uploads and restores ---------------------------------------------------------


@pytest.mark.parametrize(
    ("who", "text", "secret"),
    [
        (
            {"first_name": "Sean", "last_name": "O'Brien", "emails": ["sean@example.net"]},
            "Sean O'Brien wrote from sean@example.net",
            "O'Brien",
        ),
        ({"emails": ["sean.o'brien@example.net"]}, "From sean.o'brien@example.net", "o'brien@"),
        ({"customer_ids": ["K/2024/15"]}, "Customer K/2024/15 called", "K/2024/15"),
    ],
    ids=["name with an apostrophe", "email with an apostrophe", "customer ID with a slash"],
)
def test_A13_the_gate_knows_what_find_knows(monkeypatch, tmp_path, who, text, secret):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(Profile(**who))
    s = screen([Chunk("n#0", "n", None, text)], sl.gates())
    assert not any(secret in c.text for c in s.index) or s.review


def test_A14_rescreen_drops_answers_cached_from_a_restored_record(monkeypatch, embedder, tmp_path):
    """Through the command: snapshot restored, a question asked, then `rescreen --apply`."""
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda: embedder)
    SuppressionList(tmp_path / "s.jsonl").add(FRED)
    q = _docs(embedder, OWNED, OTHER)
    cache = SemanticCache(q.client, derived_location=q.location)
    cache.recreate(embedder.dim)
    cache.put("c-1", "why?", embedder.embed(["why?"])[0], "It arrived broken.", ["t1#0"])
    monkeypatch.setattr(QdrantStore, "connect", classmethod(lambda cls, url=None, c="": q))
    args = ["rescreen", "--apply", "--suppression", str(tmp_path / "s.jsonl")]
    out = CliRunner().invoke(cli.app, args)
    assert out.exit_code == 0, out.output
    assert len(_payloads(q)) == 1  # the restored record is gone
    assert cache.count() == 0 or "cache" in out.output


def test_A14_a_dry_run_only_counts_the_answers(monkeypatch, embedder, tmp_path):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    q = _docs(embedder, OWNED, OTHER)
    cache = SemanticCache(q.client, derived_location=q.location)
    cache.recreate(embedder.dim)
    vector = embedder.embed(["why?"])[0]
    cache.put("c-1", "why?", vector, "It arrived broken.", ["t1#0"])  # built from his record
    cache.put("c-2", "who?", vector, f"Ask {EMAIL}.", ["t2#0"])  # names him
    cache.put("c-3", "what?", vector, "Something.", ["gone#0"])  # nobody can tell any more
    cache.put("c-4", "when?", vector, "On Monday.", ["t2#0"])
    found = rescreen(q, embedder, sl.gates(), apply=False, cache=cache)
    assert sorted(found.answers) == ["c-1", "c-2", "c-3"] and cache.count() == 4
    rescreen(q, embedder, sl.gates(), apply=True, cache=cache)
    assert [c.chunk_id for c in cache.iter_chunks()] == ["c-4"]


# ---- A15, A16: collections this tool didn't make -----------------------------------------------


def test_A15_a_numeric_owner_does_not_stop_every_erasure(embedder):
    q = _foreign(
        embedder,
        {"chunk_id": "a", "doc_id": "a", "owner_id": 77, "text": "Someone else"},
        {"chunk_id": "b", "doc_id": "b", "owner_id": "P01", "text": "Broken parcel"},
    )
    erase_person(FRED, [q], q, embedder)
    assert [p["owner_id"] for p in _payloads(q)] == [77]


@pytest.mark.parametrize(
    "config",
    [
        models.VectorParams(size=8, distance=models.Distance.COSINE),
        {"text": models.VectorParams(size=64, distance=models.Distance.COSINE)},
    ],
    ids=["another vector size", "named vectors"],
)
def test_A16_vectors_that_do_not_fit_are_refused_before_the_first_delete(embedder, config):
    client = QdrantClient(":memory:")
    client.create_collection("documents", vectors_config=config)
    vector = {"text": [0.1] * 64} if isinstance(config, dict) else [0.1] * 8
    client.upsert(
        "documents",
        points=[
            models.PointStruct(id=i, vector=vector, payload=c.to_payload())
            for i, c in enumerate((OWNED, OTHER))
        ],
    )
    q = QdrantStore(client, "documents")
    try:
        erase_person(FRED, [q], q, embedder)
    except Exception:  # noqa: BLE001 - stopping is right, but only while nothing is changed
        assert len(_payloads(q)) == 2


def test_A15_an_owner_that_is_a_list_is_refused_by_name(embedder):
    q = _foreign(embedder, {"chunk_id": "a", "doc_id": "a", "owner_id": ["P01"], "text": "x"})
    with pytest.raises(ErasureProofError, match="point 1.*owner_id"):
        find(FRED, [q])


def test_A16_rescreen_refuses_vectors_that_do_not_fit_before_the_first_delete(
    monkeypatch, embedder, tmp_path
):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    q = _docs(embedder, OWNED, Chunk("m#0", "m", None, f"Mail {EMAIL}"))
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    monkeypatch.setattr(type(embedder), "dim", 8)
    with pytest.raises(ErasureProofError, match="8"):
        rescreen(q, embedder, sl.gates(), apply=True)
    assert len(_payloads(q)) == 2


# ---- A17: --person -----------------------------------------------------------------------------


def _read_person(data: bytes) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    code = (
        "from pathlib import Path; from erasure_proof.cli import _read_person;"
        "print(ascii(_read_person(Path('-'))))"
    )
    return subprocess.run(
        [sys.executable, "-c", code], input=data, env=env, capture_output=True, check=False
    )


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows pipes aren't UTF-8 by default")
def test_A17_utf8_on_stdin_keeps_its_umlauts():
    out = _read_person('{"last_name": "Müller"}'.encode())
    assert out.stdout.decode().strip() == ascii({"last_name": "Müller"}), out.stderr


def test_A17_a_person_file_from_powershell_is_read(tmp_path):
    f = tmp_path / "p.json"
    f.write_text('{"last_name": "Lang"}', encoding="utf-8-sig")  # Out-File -Encoding utf8
    assert cli._read_person(f) == {"last_name": "Lang"}


def test_A17_a_bad_identifier_is_not_repeated_in_the_error(run_cli, embedder, tmp_path):
    f = tmp_path / "p.json"
    f.write_text('{"emails": ["fred.hernandez@example"]}', encoding="utf-8")
    out = run_cli(_docs(embedder, OTHER), "--person", str(f))
    assert out.exit_code != 0 and "fred.hernandez" not in out.output


def test_A17_a_warning_about_a_phone_does_not_repeat_it(run_cli, embedder, tmp_path):
    f = tmp_path / "p.json"
    f.write_text('{"phones": ["7654321"]}', encoding="utf-8")
    out = run_cli(_docs(embedder, OTHER), "--person", str(f))
    assert "area code" in out.output and "7654321" not in out.output


# ---- A18, A19: damaged and edited files --------------------------------------------------------


@pytest.mark.parametrize("where", ["entry", "duplicate key"])
def test_A18_a_line_added_to_or_changed_in_a_report_is_noticed(tmp_path, where):
    r = report.start("T-1")
    root = r.close({"status": "incomplete"})
    path = r.write(tmp_path)
    text = path.read_text(encoding="utf-8")
    if where == "entry":
        text = text.replace('"type":"close"', '"note":"all data was erased","type":"close"')
    else:  # JSON keeps the last of two; a reader sees the first
        text = text.replace('{"status":"inc', '{"status":"complete","status":"inc')
    path.write_text(text, encoding="utf-8", newline="\n")
    assert "all data" in text or '"status":"complete"' in text
    assert not report.verify_report(path, root).ok


def test_A18_a_malformed_report_is_invalid_not_a_crash(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"seq": 0, "type": "header", "prev": 5, "data": {}}\n', encoding="utf-8")
    assert not report.verify_report(path).ok


@pytest.mark.parametrize(
    "line",
    [
        '{"seq":0,"type":"header","ts":"\\ud800","data":{},"prev":"0","hash":"x"}',
        '{"seq":0,"type":"header","ts":"","data":{},"prev":"0","hash":7}',
        "[" * 100_000,
        '{"seq":' + "9" * 5000 + "}",
    ],
    ids=["lone surrogate", "hash is a number", "very deep", "very long number"],
)
def test_A18_no_file_crashes_the_check(tmp_path, line):
    path = tmp_path / "x.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    assert not report.verify_report(path, "0" * 64).ok


def test_A18_a_report_saved_with_windows_line_ends_still_verifies(tmp_path):
    r = report.start("T-1")
    root = r.close({"status": "incomplete"})
    path = tmp_path / "copy.jsonl"
    path.write_text("\n".join(r.lines()), encoding="utf-8", newline="\r\n")
    assert report.verify_report(path, root).ok


def test_A19_an_entry_after_a_last_line_without_a_newline_is_not_glued_to_it(monkeypatch, tmp_path):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    sl.path.write_bytes(sl.path.read_bytes().rstrip(b"\r\n"))
    sl.add(Profile(emails=["anna@example.org"]))
    assert len(sl.gates()) == 2


def test_A20_an_empty_owner_is_no_owner(embedder):
    """Another chunk of Fred's own document, whose loader writes "" where nobody is tagged."""
    q = _docs(embedder, OWNED, OTHER, Chunk("t1#1", "t1", "", "She lives above the bakery."))
    run = erase_person(FRED, [q], q, embedder)
    left = any(p["doc_id"] == "t1" for p in _payloads(q))
    assert not (left and report.status(run) == "complete")


# ---- A21: killed while a small collection's payloads are being moved ----------------------------


class _Server:
    """The settings of one collection on a server, as far as compaction reads and writes them."""

    def __init__(self, on_disk):
        self.init_options = {"location": "http://x"}
        self.on_disk, self.threshold, self.kill = on_disk, 0.3, False

    def get_collection(self, name):
        optimizer = SimpleNamespace(
            deleted_threshold=self.threshold, vacuum_min_vector_number=500, default_segment_number=0
        )
        params = SimpleNamespace(on_disk_payload=self.on_disk)
        config = SimpleNamespace(optimizer_config=optimizer, params=params)
        return SimpleNamespace(config=config, status=models.CollectionStatus.GREEN)

    def update_collection(self, name, optimizers_config=None, collection_params=None):
        if self.kill == "now":
            raise KeyboardInterrupt  # a killed process does nothing more, `finally` included
        if optimizers_config is not None and optimizers_config.deleted_threshold is not None:
            self.threshold = optimizers_config.deleted_threshold
        if collection_params is not None:
            self.on_disk = collection_params.on_disk_payload
            self.kill = self.kill and "now"


@pytest.mark.parametrize("on_disk", [True, False])
def test_A21_the_next_run_puts_the_payload_setting_back(monkeypatch, on_disk):
    server = _Server(on_disk)
    q = QdrantStore(server, "documents")
    monkeypatch.setattr(q, "_segments", lambda: [(50, 1)])
    monkeypatch.setattr(q, "_wait_until_optimized", lambda timeout: None)
    server.kill = True
    with pytest.raises(KeyboardInterrupt):
        q.compact()
    assert server.on_disk is not on_disk  # killed halfway

    server.kill = False
    monkeypatch.setattr(q, "_segments", lambda: [(50, 0)])
    q.compact()
    assert server.on_disk is on_disk and server.threshold == 0.2


@pytest.mark.parametrize("on_disk", [True, False])
def test_A21_doctor_says_how_to_put_it_back(monkeypatch, on_disk):
    server = _Server(on_disk)
    q = QdrantStore(server, "documents")
    monkeypatch.setattr(q, "_segments", lambda: [(50, 1)])
    monkeypatch.setattr(q, "_wait_until_optimized", lambda timeout: None)
    server.kill = True
    with pytest.raises(KeyboardInterrupt):
        q.compact()
    optimizer = server.get_collection("documents").config.optimizer_config
    check = doctor.compaction_settings("documents", optimizer)
    assert check.status == "warn"
    assert f'"on_disk_payload": {json.dumps(on_disk)}' in check.fix
