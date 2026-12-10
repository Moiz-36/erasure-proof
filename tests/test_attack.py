"""Adversarial tests: each one asserts what SHOULD happen. A failure is a break.

Groups: bad input (A), missed matches (B), report privacy (C), stores and crashes (D).
"""

import hashlib
import json
import os
import uuid
from dataclasses import asdict

import pytest
from typer.testing import CliRunner

from erasure_proof import cli, report
from erasure_proof.erase import plan
from erasure_proof.find import find
from erasure_proof.find.content import find_in_text
from erasure_proof.ingest import index, to_chunks
from erasure_proof.pipeline import erase_person
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk
from erasure_proof.stores.files import SourceFileStore
from erasure_proof.stores.qdrant import QdrantStore, point_id
from erasure_proof.stores.query_log import QueryLogStore

KEY = bytes(32)


@pytest.fixture
def indexed(monkeypatch, dataset, embedder):
    s = QdrantStore.connect(":memory:", collection="documents")
    index(s, embedder, to_chunks([asdict(d) for d in dataset.documents]))
    monkeypatch.setattr(QdrantStore, "connect", classmethod(lambda cls, url=None, c="x": s))
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda: embedder)
    return s


def _cli_hits(args):
    out = CliRunner().invoke(cli.app, ["find", *args, "--json", "--qdrant-url", ":memory:"])
    rows = [json.loads(line) for line in out.output.splitlines() if line.startswith("{")]
    return out, rows


# ---- A. bad input reaches the matcher -------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        ["--email", ""],
        ["--customer-id", ""],
        ["--phone", "n/a"],
        ["--last-name", "Smith", "--email", " "],
    ],
    ids=["empty-email", "empty-customer-id", "garbage-phone", "blank-email"],
)
def test_A1_blank_or_garbage_identifier_is_rejected(indexed, args):
    """A typo in a script must not turn into 'every record is this person'."""
    out, rows = _cli_hits(args)
    high = {r["chunk_id"] for r in rows if r.get("confidence") == "high"}
    assert out.exit_code != 0 or not high, f"{len(high)} records marked HIGH for {args}"


def test_A1b_blank_email_would_erase_everything(indexed, embedder):
    """Same bug at the pipeline level: how much would erase actually act on?

    Changed: Profile now rejects the blank email outright, which is the fix. If it ever
    accepts one again, erase must still act on nothing.
    """
    try:
        profile = Profile(last_name="Nobody", emails=[""])
    except ValueError:
        return
    total = indexed.count()
    p = plan(find(profile, [indexed]))
    assert len(p.steps) == 0, f"{len(p.steps)} of {total} records would be deleted/redacted"


def test_A1c_apply_refuses_a_plan_that_touches_most_of_the_store(monkeypatch, indexed, tmp_path):
    """The second net (021): even if a junk identifier gets past Profile, one person is never
    most of the store. Simulated with a find that marks every record as the person."""
    from erasure_proof.find.hits import Hit

    def everything(profile, stores):
        return [
            Hit(
                location=indexed.location,
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                source="metadata",
                kind="customer_id",
                rule="owner",
                span=None,
                matched_text="",
                confidence="high",
            )
            for c in indexed.iter_chunks()
        ]

    monkeypatch.setattr(cli, "find", everything)
    before = [c.text for c in indexed.iter_chunks()]
    args = ["erase", "--email", "a@example.net", "--apply", "--yes", "--ticket", "T-1"]
    out = CliRunner().invoke(cli.app, [*args, "--report-dir", str(tmp_path), "--no-suppress"])
    assert out.exit_code != 0 and "refusing to erase" in out.output
    assert [c.text for c in indexed.iter_chunks()] == before


@pytest.mark.parametrize("first,last", [("Fred", "."), ("-", "Hernandez"), (" ", "Hernandez")])
def test_A2_punctuation_names_do_not_become_surname_only(first, last):
    """'Surname alone is never a variant' (profile.py). Punctuation must not sneak one in.

    Changed: a name part with no letters is now rejected, which is the fix.
    """
    try:
        p = Profile(first_name=first, last_name=last)
    except ValueError:
        return
    text = "Ms Jones met Mr Hernandez and Hernandez family. Mr talked."
    hits = [m.text for m in find_in_text(text, p)]
    single = [h for h in hits if len(h.replace(".", " ").split()) < 2]
    assert not single, f"one-word matches: {single}"


# ---- B. real-world spellings that are missed -----------------------------------------------


def test_B1_nfd_unicode_name_is_found():
    """macOS file names and many PDF extracts store 'ü' as u + combining diaeresis."""
    p = Profile(first_name="Jürgen", last_name="Müller")
    nfd = "Ticket von Ju\u0308rgen Mu\u0308ller wegen Rechnung."  # both as escapes (B7)
    assert find_in_text(nfd, p), "NFD-encoded name not found"


@pytest.mark.parametrize(
    "written",
    ["+49 (0)151 2215279", "(0151) 2215279", "+49 (151) 2215279", "0151 22 15 27 9"],
)
def test_B2_common_german_phone_formats(written):
    p = Profile(last_name="X", phones=["+49 151 2215279"])
    assert find_in_text(f"Rückruf an {written} bitte.", p), f"missed {written!r}"


def test_B3_non_german_phone_is_found():
    p = Profile(last_name="X", phones=["+44 20 7946 0958"])
    assert find_in_text("Call +44 20 7946 0958 today", p), "UK number given exactly, not found"


@pytest.mark.parametrize(
    "written",
    ["fred.hernandez\u200b@example.net", "mailto:FRED.HERNANDEZ@EXAMPLE.NET"],
    ids=["zero-width-space", "mailto-upper"],
)
def test_B4_email_noise(written):
    p = Profile(last_name="Hernandez", emails=["fred.hernandez@example.net"])
    assert find_in_text(f"Contact: {written}", p), f"missed {written!r}"


# ---- C. the report must not hold a guessable hash of an identifier --------------------------


def test_C1_point_id_does_not_leak_scrubbed_chunk_id(embedder):
    """The scrubber hides a chunk_id that contains the email, but the report also writes
    point_id = uuid5(public namespace, chunk_id). Anyone with the source code and a guess of the
    email can recompute it and confirm the person was in the report."""
    s = QdrantStore.connect(":memory:", collection="docs")
    email = "fred.hernandez@example.net"
    chunks = [
        Chunk(f"{email}#0", f"{email}", "P01", f"Ticket from {email}: refund please."),
        Chunk("doc-2#0", "doc-2", "P02", "Unrelated ticket about a parcel."),
    ]
    s.recreate(embedder.dim)
    s.upsert(chunks, embedder.embed([c.text for c in chunks]))
    profile = Profile(
        first_name="Fred", last_name="Hernandez", emails=[email], customer_ids=["P01"]
    )
    run = erase_person(profile, [s], s, embedder, content_hash=report.content_hasher(KEY))
    r = report.from_run(run, profile, "DSR-1", vectors_location=s.location, has_content_key=True)
    body = "\n".join(json.dumps(e) for e in r.entries)
    guessed = point_id(f"{email}#0")  # what an outsider computes from a guessed email
    assert guessed not in body, "report holds an unkeyed, recomputable hash of the email"


# ---- D. stores: crashes and silent skips ----------------------------------------------------


def test_D1_one_latin1_source_file_does_not_stop_the_scan(tmp_path):
    (tmp_path / "a.txt").write_text("Ticket from Fred Hernandez, P01", encoding="utf-8")
    (tmp_path / "b.txt").write_bytes("Kunde Jürgen Müller, Straße".encode("latin-1"))
    store = SourceFileStore(tmp_path)
    profile = Profile(first_name="Fred", last_name="Hernandez", customer_ids=["P01"])
    hits = find(profile, [store])  # must not raise
    assert any(h.chunk_id == "a.txt" for h in hits)


def test_D2_bad_query_log_line_does_not_stop_the_scan(tmp_path):
    log = tmp_path / "q.jsonl"
    log.write_text(
        '{"id":"q-1","user_id":"P01","query":"my bill"}\n'
        '{"id":"q-2","user_id":null,"query":"cut off by a cra\n'
        '{"id":"q-3","user_id":null,"query":"fred.hernandez@example.net tickets"}\n'
    )
    profile = Profile(last_name="Hernandez", emails=["fred.hernandez@example.net"])
    hits = find(profile, [QueryLogStore(log)])
    assert {h.chunk_id for h in hits} >= {"q-3"}


def test_D3_query_log_rewrite_loses_no_concurrent_writes(tmp_path, monkeypatch):
    """The RAG app keeps appending while erase rewrites the log.

    Changed from the attack agent's version, which appended from inside the rewrite on the
    same thread: with a lock that can only deadlock. The real case is another writer, here a
    thread, appending in the middle of the rewrite. It waits for the lock, then appends.
    """
    import threading

    path = tmp_path / "q.jsonl"
    log = QueryLogStore(path)
    log.append("fred.hernandez@example.net open tickets", entry_id="q-1")
    log.append("someone else's question", entry_id="q-2")
    real_changed = QueryLogStore._changed
    writer = threading.Thread(
        target=lambda: QueryLogStore(path).append("new question from another user", entry_id="q-3")
    )

    def changed_while_app_writes(lines, change):
        if not writer.is_alive() and writer.ident is None:
            writer.start()  # mid-rewrite: the snapshot is read, the swap hasn't happened
        return real_changed(lines, change)

    monkeypatch.setattr(QueryLogStore, "_changed", staticmethod(changed_while_app_writes))
    log.delete_chunks(["q-1"])
    writer.join(timeout=10)
    ids = [c.chunk_id for c in log.iter_chunks()]
    assert "q-3" in ids, f"another user's query was lost: {ids}"
    assert "q-1" not in ids


def test_D3b_writer_without_the_lock_is_carried_over(tmp_path, monkeypatch):
    """A program that appends without taking the lock: the tail is picked up before the swap."""
    path = tmp_path / "q.jsonl"
    log = QueryLogStore(path)
    log.append("fred.hernandez@example.net open tickets", entry_id="q-1")
    real_changed = QueryLogStore._changed
    done = []

    def changed_then_raw_append(lines, change):
        out = real_changed(lines, change)
        if not done:
            done.append(1)
            with path.open("a", encoding="utf-8") as f:  # no lock, like a foreign writer
                f.write('{"id": "q-9", "user_id": null, "query": "late question"}\n')
        return out

    monkeypatch.setattr(QueryLogStore, "_changed", staticmethod(changed_then_raw_append))
    log.delete_chunks(["q-1"])
    assert [c.chunk_id for c in log.iter_chunks()] == ["q-9"]


def test_D4_other_file_types_in_sources_are_scanned_or_reported(tmp_path, embedder):
    (tmp_path / "ticket.md").write_text("Fred Hernandez, fred.hernandez@example.net, P01")
    (tmp_path / "x.txt").write_text("nothing here")
    store = SourceFileStore(tmp_path)
    vectors = QdrantStore.connect(":memory:", collection="v")
    vectors.recreate(embedder.dim)
    profile = Profile(last_name="Hernandez", emails=["fred.hernandez@example.net"])
    run = erase_person(profile, [vectors, store], vectors, embedder)
    report.from_run(run, profile, "DSR-2", vectors_location=vectors.location)
    # Changed: a redacted file legitimately still exists. What matters is the email is gone.
    md = tmp_path / "ticket.md"
    assert not md.exists() or "fred.hernandez@example.net" not in md.read_text(encoding="utf-8")
    assert run.complete


def test_D4b_unreadable_file_types_make_the_run_incomplete_and_are_listed(tmp_path, embedder):
    (tmp_path / "ticket.docx").write_bytes(b"PK\x03\x04 binary Fred Hernandez")
    (tmp_path / "x.txt").write_text("nothing here")
    store = SourceFileStore(tmp_path)
    vectors = QdrantStore.connect(":memory:", collection="v")
    vectors.recreate(embedder.dim)
    profile = Profile(last_name="Hernandez", emails=["fred.hernandez@example.net"])
    run = erase_person(profile, [vectors, store], vectors, embedder)
    r = report.from_run(run, profile, "DSR-3", vectors_location=vectors.location)
    assert run.complete is False
    gaps = [e["data"] for e in r.entries if e["type"] == "gap"]
    assert any(g["kind"] == "not_scanned" and g["path"] == "ticket.docx" for g in gaps)


def test_D5_symlink_in_sources_fails_before_anything_is_erased(tmp_path, embedder):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "elsewhere.txt").write_text("Fred Hernandez fred.hernandez@example.net")
    src = tmp_path / "src"
    src.mkdir()
    os.symlink(outside / "elsewhere.txt", src / "link.txt")
    vectors = QdrantStore.connect(":memory:", collection="v")
    chunks = [Chunk("doc-1#0", "doc-1", "P01", "Fred Hernandez fred.hernandez@example.net")]
    vectors.recreate(embedder.dim)
    vectors.upsert(chunks, embedder.embed([c.text for c in chunks]))
    profile = Profile(last_name="Hernandez", emails=["fred.hernandez@example.net"])
    try:
        erase_person(profile, [vectors, SourceFileStore(src)], vectors, embedder)
    except ValueError:
        # It may refuse, but then it must not have half-erased: the vector must still be there.
        assert vectors.count() == 1, "crashed AFTER deleting from Qdrant: half-done, no report"


def test_D6_verify_report_rejects_garbage_cleanly(tmp_path):
    for i, line in enumerate(["[1, 2]", '{"seq": 0, "data": [1]}', "42"]):
        p = tmp_path / f"r{i}.jsonl"
        p.write_text(line + "\n")
        res = report.verify_report(p)  # must return not-ok, never raise
        assert not res.ok


def test_D7_report_hash_is_independent_of_python_hash_seed():
    h1 = report.entry_hash(report.GENESIS, 0, "header", "t", {"b": 1, "a": "ü"})
    h2 = hashlib.sha256(
        (report.GENESIS + '{"data":{"a":"ü","b":1},"seq":0,"ts":"t","type":"header"}').encode()
    ).hexdigest()
    assert h1 == h2


def test_D8_uuid_namespace_is_fixed():
    assert point_id("x") == str(uuid.uuid5(uuid.UUID("6f1c3f0e-8a52-4c6e-9d1b-2b7f5f0e3a41"), "x"))


# ---- E. end to end: the attack's Jürgen Müller record (#3) ----------------------------------

NFD = "Ju\u0308rgen Mu\u0308ller"  # u + combining diaeresis
ZW_EMAIL = "juergen.mueller\u200b@example.de"


def test_E1_messy_record_is_erased_and_the_run_is_honest(embedder):
    text = f"Kunde {NFD}, Mail {ZW_EMAIL}, Rückruf (0151) 2215279 bitte."
    s = QdrantStore.connect(":memory:", collection="docs")
    chunks = [
        Chunk("d1#0", "d1", None, text),
        Chunk("d2#0", "d2", None, "Unrelated ticket about a parcel."),
    ]
    s.recreate(embedder.dim)
    s.upsert(chunks, embedder.embed([c.text for c in chunks]))
    profile = Profile(
        first_name="Jürgen",
        last_name="Müller",
        emails=["juergen.mueller@example.de"],
        phones=["+49 151 2215279"],
    )
    run = erase_person(profile, [s], s, embedder)
    left = {c.chunk_id: c.text for c in s.iter_chunks()}
    d1 = left.get("d1#0", "")
    assert "example.de" not in d1 and "2215279" not in d1 and "Mu\u0308ller" not in d1
    assert left["d2#0"] == "Unrelated ticket about a parcel."
    assert run.complete


def test_E2_suppression_gate_catches_the_messy_reupload(tmp_path):
    from erasure_proof.suppress import SuppressionList, screen

    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(
        Profile(last_name="Smith", emails=["ann.smith@example.co.uk"], phones=["+44 20 7946 0958"])
    )
    chunk = Chunk("u1#0", "u1", None, "Reach ann.smith\u200b@example.co.uk or 0044 (20) 7946 0958.")
    out = screen([chunk], sl.gates())
    texts = " ".join(c.text for c in out.index)
    assert "example.co.uk" not in texts and "7946" not in texts


def test_E3_redaction_keeps_the_rest_of_an_nfd_text_intact():
    p = Profile(first_name="Jürgen", last_name="Müller", emails=["juergen.mueller@example.de"])
    text = f"Grüße an {NFD} und Frau Schäfer."
    [m] = find_in_text(text, p)
    assert text[m.start : m.end] == NFD == m.text  # the original characters, not the NFC copy
