"""Second failure-mode review (G1-G17), test-first. Each test names the finding it proves fixed."""

import http.client
import json
import os
import socket
import types
from typing import ClassVar

import pytest
from qdrant_client import models
from typer.testing import CliRunner

from erasure_proof import cli, doctor, report, rescreen
from erasure_proof.find import find
from erasure_proof.ingest import index
from erasure_proof.pipeline import compaction, erase_person
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk
from erasure_proof.stores import qdrant as qdrant_mod
from erasure_proof.stores.files import SourceFileStore
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.stores.query_log import QueryLogStore
from erasure_proof.stores.semantic_cache import SemanticCache
from erasure_proof.suppress import SuppressionList, screen

EMAIL = "fred.hernandez@example.net"
FRED = Profile(first_name="Fred", last_name="Hernandez", emails=[EMAIL], customer_ids=["P01"])
# Names nobody: only the owner tag in Qdrant says this document is Fred's.
PLAIN = "The parcel arrived broken. The customer wants a refund to the old account."
OTHER = "Quarterly invoice question from Acme, answered on Monday."


def _docs(embedder, *chunks: Chunk) -> QdrantStore:
    s = QdrantStore.connect(":memory:", collection="documents")
    s.recreate(embedder.dim)
    s.upsert(chunks, embedder.embed([c.text for c in chunks]))
    return s


class World:
    """Fred owns t1 in Qdrant; its source file and a cached answer never name him."""

    def __init__(self, embedder, root):
        self.q = _docs(
            embedder, Chunk("t1#0", "t1", "P01", PLAIN), Chunk("t2#0", "t2", "P02", OTHER)
        )
        self.cache = SemanticCache(self.q.client, derived_location=self.q.location)
        self.cache.recreate(embedder.dim)
        self.cache.put("c-1", "why?", embedder.embed(["why?"])[0], "It arrived broken.", ["t1#0"])
        self.files = SourceFileStore(root / "src")
        self.files.write([("t1", PLAIN), ("t2", OTHER)])
        self.stores = [self.q, self.cache, self.files]

    def left(self) -> set[str]:
        """What is left of Fred, read from the stores directly, not with the tool's Find."""
        out = {"file"} if (self.files.root / "t1.txt").exists() else set()
        points, _ = self.q.client.scroll("documents", limit=100)
        out |= {"qdrant"} if any(p.payload["chunk_id"] == "t1#0" for p in points) else set()
        cached, _ = self.q.client.scroll("semantic_cache", limit=100)
        return out | ({"cache"} if cached else set())


@pytest.fixture
def world(embedder, tmp_path):
    return World(embedder, tmp_path)


@pytest.fixture
def cli_world(monkeypatch, embedder, world, tmp_path):
    monkeypatch.setattr(QdrantStore, "connect", classmethod(lambda cls, url=None, c="x": world.q))
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda: embedder)
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    monkeypatch.delenv("ERASURE_PROOF_CONTENT_KEY", raising=False)
    return world


def _erase(tmp_path, *who, ticket="T-1", extra=()):
    args = ["erase", *who, "--apply", "--ticket", ticket, "--sources", str(tmp_path / "src")]
    args += ["--query-log", str(tmp_path / "log.jsonl"), "--report-dir", str(tmp_path / "r")]
    return CliRunner().invoke(cli.app, [*args, "--suppression", str(tmp_path / "s.jsonl"), *extra])


WHO = ["--last-name", "Hernandez", "--customer-id", "P01"]


def _reports(tmp_path) -> list[list[dict]]:
    paths = sorted((tmp_path / "r").glob("*.jsonl"), key=lambda p: p.stat().st_mtime_ns)
    return [[json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x] for p in paths]


def _status(entries) -> str:
    return entries[-1]["data"]["status"]


# ---- G1: a run that dies between stores can still be finished ----------------------------------


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("victim", ["files", "cache", "q"])
def test_G1_a_re_run_after_a_crash_leaves_nothing(monkeypatch, embedder, world, victim, when):
    # Patch the one store object, not its class: the cache is a QdrantStore inside.
    store = getattr(world, victim)
    real = store.delete_chunks

    def die(ids):
        if when == "after":
            real(ids)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(store, "delete_chunks", die)
        with pytest.raises(KeyboardInterrupt):
            erase_person(FRED, world.stores, world.q, embedder)
    erase_person(FRED, world.stores, world.q, embedder)
    assert world.left() == set()


def test_G1_a_crash_between_batches_keeps_the_header_that_ties_the_name(monkeypatch, embedder):
    """The email in the header says which Hernandez the body means. Redact the header last."""
    monkeypatch.setattr(qdrant_mod, "UPSERT_BATCH", 1)
    q = _docs(
        embedder,
        Chunk("d#0", "d", None, f"From: {EMAIL}"),
        Chunk("d#1", "d", None, "Mr. Hernandez was charged twice."),
    )
    real, calls = q.client.upsert, []

    def second_call_dies(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(q.client, "upsert", second_call_dies)
        with pytest.raises(KeyboardInterrupt):
            erase_person(FRED, [q], q, embedder)
    erase_person(FRED, [q], q, embedder)
    assert not any("Hernandez" in c.text for c in q.iter_chunks())


# ---- G2: finishing an interrupted run also compacts what the dead run changed ------------------


def test_G2_a_resumed_run_compacts_stores_the_dead_run_changed(monkeypatch, embedder, world):
    erase_person(FRED, world.stores, world.q, embedder, compact=False)  # died before compacting
    run = erase_person(FRED, world.stores, world.q, embedder, resuming=True)
    assert set(run.physical) == {world.q.location, world.cache.location}
    assert report.status(run) == "complete"


def test_G2_a_run_that_found_nothing_and_resumes_nothing_compacts_nothing(embedder, world):
    nobody = Profile(emails=["nobody@example.org"])
    assert erase_person(nobody, world.stores, world.q, embedder).physical == {}


# ---- G3: an incomplete run can be finished under the same ticket -------------------------------


def _incomplete_then_fixed(tmp_path):
    scan = tmp_path / "src" / "scan.pdf"
    scan.write_bytes(b"%PDF")
    out = _erase(tmp_path, *WHO)
    assert out.exit_code == 0, out.output
    scan.unlink()  # the operator checked it by hand


def test_G3_fixing_the_gap_and_re_running_closes_as_complete(cli_world, tmp_path):
    _incomplete_then_fixed(tmp_path)
    out = _erase(tmp_path, *WHO)
    assert out.exit_code == 0, out.output
    first, second = _reports(tmp_path)
    assert (_status(first), _status(second)) == ("incomplete", "complete")
    # It says what it finishes: a run that reported a gap, not one that was interrupted.
    header = second[0]["data"]
    assert header["finishes_incomplete_report"] == first[0]["data"]["report_id"]
    assert "resumes_interrupted_run" not in header
    assert not list((tmp_path / "r").glob("*.inprogress"))


def test_G3_a_re_run_for_someone_else_is_refused(cli_world, tmp_path):
    """Finding nothing means "already erased" only for the person the first run erased."""
    _incomplete_then_fixed(tmp_path)
    out = _erase(tmp_path, "--last-name", "Hernandez", "--customer-id", "P10")  # a typo
    assert out.exit_code != 0 and "different" in out.output
    assert len(_reports(tmp_path)) == 1


def test_G3_a_re_run_may_add_an_identifier(cli_world, tmp_path):
    _incomplete_then_fixed(tmp_path)
    out = _erase(tmp_path, *WHO, "--email", EMAIL)
    assert out.exit_code == 0, out.output
    assert _status(_reports(tmp_path)[-1]) == "complete"


def test_G3_the_journal_holds_no_readable_identifier(cli_world, tmp_path):
    _incomplete_then_fixed(tmp_path)
    (journal,) = (tmp_path / "r").glob("*.inprogress")
    text = journal.read_text(encoding="utf-8").lower()
    assert "p01" not in text and "hernandez" not in text


# ---- G4: a missing or short suppression key is refused, never used -----------------------------


@pytest.mark.parametrize("content", ["", "abcd", '{"1": ""}', '{"1": "abcd"}'])
def test_G4_a_short_key_file_is_refused(monkeypatch, tmp_path, content):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.key_path.write_text(content, encoding="utf-8")
    os.chmod(sl.key_path, 0o600)
    with pytest.raises(RuntimeError, match="32 bytes"):
        sl.add(FRED)
    assert not sl.path.exists()


def test_G4_a_short_key_from_the_environment_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("ERASURE_PROOF_SUPPRESSION_KEYS", "1:abcd")
    with pytest.raises(RuntimeError, match="32 bytes"):
        SuppressionList(tmp_path / "s.jsonl").keys()


def test_G4_new_keys_are_on_disk_before_they_are_used(monkeypatch, tmp_path):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    synced, real = [], os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(os.fstat(fd).st_size), real(fd)))
    sl.rotate_key()  # the first key
    sl.rotate_key()  # a rotation
    assert len(synced) == 2 and all(size > 64 for size in synced)


# ---- G5: only a newline ends a query-log row ---------------------------------------------------


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\x85"])
def test_G5_a_unicode_line_break_in_a_question_keeps_the_row_whole(embedder, tmp_path, sep):
    log = QueryLogStore(tmp_path / "log.jsonl")
    log.append(f"Why was I charged?{sep}My flat is above the bakery", user_id="P01")
    log.append(f"Opening{sep}hours?", user_id="P02")
    q = _docs(embedder, Chunk("t2#0", "t2", "P02", OTHER))
    erase_person(FRED, [q, log], q, embedder)
    (row,) = [json.loads(x) for x in log.path.read_text(encoding="utf-8").split("\n") if x]
    assert (row["user_id"], row["query"]) == ("P02", f"Opening{sep}hours?")


# ---- G6: a damaged log line is a record like any other -----------------------------------------


def test_G6_an_invalid_utf8_line_is_erased_not_a_crash(embedder, tmp_path):
    log = QueryLogStore(tmp_path / "log.jsonl")
    keep = b'{"id":"q-2","query":"caf\xc3'  # cut off mid-character
    log.path.write_bytes(f'{{"id":"q-1","query":"{EMAIL} caf'.encode() + b"\xc3\n" + keep + b"\n")
    q = _docs(embedder, Chunk("t2#0", "t2", "P02", OTHER))
    run = erase_person(FRED, [q, log], q, embedder, content_hash=report.content_hasher(b"k" * 32))
    data = log.path.read_bytes()
    assert run.complete and EMAIL.encode() not in data and keep in data


def test_G6_an_escaped_lone_surrogate_in_a_row_can_be_redacted(embedder, tmp_path):
    log = QueryLogStore(tmp_path / "log.jsonl")
    log.path.write_text(f'{{"id":"q-1","query":"{EMAIL} \\ud83d"}}\n', encoding="utf-8")
    q = _docs(embedder, Chunk("t2#0", "t2", "P02", OTHER))
    run = erase_person(FRED, [q, log], q, embedder, content_hash=report.content_hasher(b"k" * 32))
    assert run.complete and json.loads(log.path.read_bytes())["query"] == "[EMAIL] \ud83d"


def test_G6_doctor_reads_a_damaged_log(tmp_path):
    (tmp_path / "log.jsonl").write_bytes(b"caf\xc3\n")
    assert doctor._query_log(tmp_path / "log.jsonl").status == "ok"


# ---- G7: what can't be read is listed, and the run is incomplete -------------------------------


def test_G7_an_unreadable_folder_makes_the_run_incomplete(monkeypatch, embedder, world):
    hr = world.files.root / "hr"
    hr.mkdir()
    (hr / "x.txt").write_text(EMAIL, encoding="utf-8")
    real = os.scandir

    def deny(path="."):
        if str(path).endswith("hr"):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", deny)
    run = erase_person(FRED, world.stores, world.q, embedder)
    assert "hr" in run.unscanned[world.files.location]
    assert report.status(run) == "incomplete"


def test_G7_an_unreadable_file_is_listed_and_the_rest_still_erased(monkeypatch, embedder, world):
    locked = world.files.root / "locked.txt"
    locked.write_text(EMAIL, encoding="utf-8")
    real = type(locked).open

    def deny(self, *a, **k):
        if self.name == "locked.txt":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *a, **k)

    monkeypatch.setattr(type(locked), "open", deny)
    run = erase_person(FRED, world.stores, world.q, embedder)
    assert "locked.txt" in run.unscanned[world.files.location]
    assert not run.complete and world.left() == set()


# ---- G8 / G17: rescreen ------------------------------------------------------------------------


class Disk(QdrantStore):
    """An in-memory store that claims to have segments, with a scripted compaction."""

    on_server = True
    outcomes: ClassVar[list] = []

    def compact(self, timeout: float = 300.0) -> bool:
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def rescreen_world(monkeypatch, embedder, tmp_path):
    monkeypatch.setenv("ERASURE_PROOF_SUPPRESSION_KEYS", "1:" + "ab" * 32)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    q = _docs(
        embedder,
        Chunk("t1#0", "t1", "P01", PLAIN),
        Chunk("t2#0", "t2", "P02", f"Acme asked {EMAIL} to call."),
    )
    disk = Disk(q.client, "documents")
    monkeypatch.setattr(QdrantStore, "connect", classmethod(lambda cls, url=None, c="x": disk))
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda: embedder)
    return disk, sl


def test_G8_a_compaction_timeout_is_reported_and_the_re_run_compacts(rescreen_world):
    disk, sl = rescreen_world
    disk.outcomes = [TimeoutError("optimizer did not finish"), True]
    args = ["rescreen", "--suppression", str(sl.path), "--apply"]
    first = CliRunner().invoke(cli.app, args)
    assert first.exit_code == 2, first.output  # records changed, the job isn't done
    assert "optimizer did not finish" in first.output and "again" in first.output
    second = CliRunner().invoke(cli.app, args)
    assert second.exit_code == 0, second.output
    assert disk.outcomes == []  # the re-run had nothing to delete, and still compacted


def test_G17_a_model_that_cannot_load_stops_rescreen_before_any_change(rescreen_world):
    disk, sl = rescreen_world

    class Offline:
        dim = 64

        def embed(self, texts):
            raise OSError("model offline")

    with pytest.raises(RuntimeError, match="Nothing was changed"):
        rescreen.rescreen(disk, Offline(), sl.gates(), apply=True)
    assert disk.count() == 2


# ---- G9: every payload field is searched, not only the text ------------------------------------


def _payload(embedder, **metadata) -> QdrantStore:
    return _docs(embedder, Chunk("m#0", "m", None, "Broken parcel, call back.", metadata))


def test_G9_identifiers_in_payload_fields_are_redacted(embedder):
    q = _payload(
        embedder,
        author=EMAIL,
        people=[{"mail": f"Fred <{EMAIL}>", "role": "buyer"}, "Acme"],
        lang="en",
    )
    run = erase_person(FRED, [q], q, embedder)
    (chunk,) = q.iter_chunks()
    assert run.complete
    assert chunk.metadata == {
        "author": "[EMAIL]",
        "people": [{"mail": "Fred <[EMAIL]>", "role": "buyer"}, "Acme"],
        "lang": "en",
    }
    assert chunk.text == "Broken parcel, call back."


def test_G9_a_numeric_customer_id_in_the_payload_is_redacted(embedder):
    q = _payload(embedder, customer=100424, pages=3, urgent=True)
    erase_person(Profile(customer_ids=["100424"]), [q], q, embedder)
    (chunk,) = q.iter_chunks()
    assert chunk.metadata == {"customer": "[ID]", "pages": 3, "urgent": True}


def test_G9_a_strong_identifier_in_a_field_decides_whose_name_the_text_means(embedder):
    q = _docs(embedder, Chunk("m#0", "m", None, "Mr. Hernandez called.", {"author": EMAIL}))
    erase_person(FRED, [q], q, embedder)
    (chunk,) = q.iter_chunks()
    assert "Hernandez" not in chunk.text and chunk.metadata == {"author": "[EMAIL]"}


def test_G9_a_name_alone_in_a_field_goes_to_review(embedder):
    q = _payload(embedder, author="Fred Hernandez")
    run = erase_person(FRED, [q], q, embedder)
    assert [h.chunk_id for h in run.review] == ["m#0"]
    assert next(q.iter_chunks()).metadata == {"author": "Fred Hernandez"}


def test_G9_the_ingestion_gate_redacts_payload_fields_too(rescreen_world):
    _, sl = rescreen_world
    chunk = Chunk("n#0", "n", None, "Broken parcel.", {"author": EMAIL, "lang": "en"})
    out = screen([chunk], sl.gates())
    assert out.redacted == ["n#0"]
    assert out.index[0].metadata == {"author": "[EMAIL]", "lang": "en"}


# ---- G10: an answer that was being written during an erasure is not cached ----------------------


class _Answer:
    """An Ollama stand-in; `during` runs while the "model" is thinking."""

    during = staticmethod(lambda: None)

    def __init__(self, **k): ...

    def answer(self, question, chunks):
        type(self).during()
        return "The parcel arrived broken."


@pytest.mark.parametrize("change", ["deleted", "redacted"])
def test_G10_an_answer_from_an_erased_chunk_is_not_cached(
    monkeypatch, embedder, cli_world, tmp_path, change
):
    w = cli_world
    w.cache.delete_chunks(["c-1"])

    def erase_meanwhile():
        if change == "deleted":
            w.q.delete_chunks(["t1#0"])
        else:
            w.q.upsert([Chunk("t1#0", "t1", None, "[NAME]")], embedder.embed(["[NAME]"]))

    monkeypatch.setattr(cli, "OllamaGenerator", _Answer)
    monkeypatch.setattr(_Answer, "during", staticmethod(erase_meanwhile))
    args = ["ask", "broken parcel refund", "--query-log", str(tmp_path / "log.jsonl")]
    out = CliRunner().invoke(cli.app, args)
    assert out.exit_code == 0, out.output
    assert list(w.cache.iter_chunks()) == []


def test_G10_an_ordinary_answer_is_still_cached(monkeypatch, cli_world, tmp_path):
    w = cli_world
    w.cache.delete_chunks(["c-1"])
    monkeypatch.setattr(cli, "OllamaGenerator", _Answer)
    args = ["ask", "broken parcel refund", "--query-log", str(tmp_path / "log.jsonl")]
    assert CliRunner().invoke(cli.app, args).exit_code == 0
    assert len(list(w.cache.iter_chunks())) == 1


# ---- G11 / G12: indexing ------------------------------------------------------------------------


def _new(n: int) -> list[Chunk]:
    return [Chunk(f"n{i}#0", f"n{i}", None, f"note {i}") for i in range(n)]


def test_G11_a_failed_upload_keeps_the_old_index(monkeypatch, embedder, world):
    def down(*a, **k):
        raise OSError("upload failed")

    monkeypatch.setattr(world.q.client, "upsert", down)
    with pytest.raises(OSError):
        index(world.q, embedder, _new(1))
    assert {c.chunk_id for c in world.q.iter_chunks()} == {"t1#0", "t2#0"}


def test_G11_a_successful_index_still_replaces_everything(embedder, world):
    world.q.client.upsert(
        "documents", [models.PointStruct(id=7, vector=[0.1] * 64, payload={"page": "foreign"})]
    )
    index(world.q, embedder, _new(2))
    assert {c.chunk_id for c in world.q.iter_chunks()} == {"n0#0", "n1#0"}


def test_G11_a_model_with_another_vector_size_still_gets_a_new_collection(world):
    class Small:
        dim = 3

        def embed(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

    index(world.q, Small(), _new(1))
    assert [c.chunk_id for c in world.q.iter_chunks()] == ["n0#0"]


def test_G11_cli_index_compacts_so_replaced_text_leaves_the_disk(rescreen_world, tmp_path):
    disk, sl = rescreen_world
    disk.outcomes = [True]
    data = tmp_path / "d.jsonl"
    data.write_text('{"doc_id": "x", "text": "new"}\n', encoding="utf-8")
    out = CliRunner().invoke(cli.app, ["index", str(data), "--suppression", str(sl.path)])
    assert out.exit_code == 0, out.output
    assert disk.outcomes == [] and disk.count() == 1


def test_G12_a_large_upload_is_sent_in_batches(monkeypatch, embedder):
    q = _docs(embedder, Chunk("t2#0", "t2", "P02", OTHER))
    real, sizes = q.client.upsert, []

    def spy(collection, points, **k):
        sizes.append(len(points))
        return real(collection, points=points, **k)

    monkeypatch.setattr(q.client, "upsert", spy)
    index(q, embedder, _new(600))
    assert max(sizes) <= 256 and q.count() == 600


# ---- G13: a file name that isn't valid UTF-8 doesn't cost the report ----------------------------

BAD_NAME = "r\udce9sum\udce9.pdf"  # how Python shows a Latin-1 name on Linux


def test_G13_a_non_utf8_file_name_still_gets_a_report(cli_world, tmp_path):
    try:
        (tmp_path / "src" / BAD_NAME).write_bytes(b"%PDF")
    except OSError:
        pytest.skip("this filesystem refuses such names")
    out = _erase(tmp_path, *WHO)
    assert out.exit_code == 0, out.exception
    (entries,) = _reports(tmp_path)
    paths = [e["data"]["path"] for e in entries if e["data"].get("kind") == "not_scanned"]
    assert paths == ["r\\udce9sum\\udce9.pdf"]
    (path,) = (tmp_path / "r").glob("*.jsonl")
    assert report.verify_report(path).ok


def test_G13_a_non_utf8_name_that_holds_an_identifier_is_scrubbed(cli_world, tmp_path):
    try:
        (tmp_path / "src" / f"{EMAIL} {BAD_NAME}").write_bytes(b"%PDF")
    except OSError:
        pytest.skip("this filesystem refuses such names")
    out = _erase(tmp_path, *WHO, "--email", EMAIL)
    assert out.exit_code == 0, out.exception
    assert EMAIL not in json.dumps(_reports(tmp_path))


# ---- G14: collections this tool didn't create ---------------------------------------------------


def _foreign(embedder, *points: tuple[int, dict]) -> QdrantStore:
    q = _docs(embedder, Chunk("t2#0", "t2", "P02", OTHER))
    q.client.upsert(
        "documents",
        [
            models.PointStruct(id=i, vector=embedder.embed([str(p)])[0], payload=p)
            for i, p in points
        ],
    )
    return q


def test_G14_points_with_their_own_ids_are_erased_in_place(embedder):
    q = _foreign(
        embedder,
        (7, Chunk("z#0", "z", None, f"Mail {EMAIL} now").to_payload()),
        (8, Chunk("y#0", "y", "P01", PLAIN).to_payload()),
    )
    run = erase_person(FRED, [q], q, embedder)
    assert run.complete and len(run.rounds) == 1
    points, _ = q.client.scroll("documents", limit=100)
    assert {p.payload["chunk_id"]: p.id for p in points if p.payload["chunk_id"] != "t2#0"} == {
        "z#0": 7
    }
    assert {p.payload["text"] for p in points} == {"Mail [EMAIL] now", OTHER}


def test_G14_the_report_names_the_real_point_id(embedder):
    q = _foreign(embedder, (7, Chunk("z#0", "z", None, f"Mail {EMAIL} now").to_payload()))
    run = erase_person(FRED, [q], q, embedder)
    r = report.from_run(run, FRED, "T-1", vectors_location=q.location)
    (action,) = [e["data"] for e in r.entries if e["type"] == "action"]
    assert action["point_id"] == "7"


@pytest.mark.parametrize("payload", [{"page_content": "x"}, {"chunk_id": "a", "doc_id": "a"}])
def test_G14_another_payload_format_is_refused_in_one_line(embedder, payload):
    q = _foreign(embedder, (9, payload))
    with pytest.raises(RuntimeError, match="point 9"):
        find(FRED, [q])


def test_G14_doctor_flags_another_payload_format(monkeypatch, embedder):
    q = _foreign(embedder, (9, {"page_content": "x"}))
    monkeypatch.setattr(QdrantStore, "connect", classmethod(lambda cls, url=None, c="x": q))
    checks = doctor._qdrant(":memory:", "documents", "semantic_cache")
    assert any(c.status == "fail" and "point 9" in c.detail for c in checks)


# ---- G15: any generator failure is a probe error, not a lost run --------------------------------


@pytest.mark.parametrize("error", [http.client.IncompleteRead(b""), KeyError("response")])
def test_G15_a_broken_answer_leaves_an_incomplete_run_with_a_report(embedder, world, error):
    class Broken:
        def answer(self, question, chunks):
            raise error

    run = erase_person(FRED, world.stores, world.q, embedder, generator=Broken())
    assert report.status(run) == "incomplete" and world.left() == set()


# ---- G16: a genuine report verifies whatever its ticket contains --------------------------------


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\x85"])
def test_G16_a_unicode_line_break_in_the_ticket_does_not_break_the_report(tmp_path, sep):
    r = report.start(f"DSR{sep}1", operator="dpo")
    r.close({"status": "complete"})
    checked = report.verify_report(r.write(tmp_path), r.root)
    assert checked.ok, checked.problems


def test_G13_find_json_prints_a_non_utf8_file_name(cli_world, tmp_path):
    try:
        (tmp_path / "src" / BAD_NAME.replace("pdf", "txt")).write_text(EMAIL, encoding="utf-8")
    except OSError:
        pytest.skip("this filesystem refuses such names")
    args = ["find", "--email", EMAIL, "--json", "--sources", str(tmp_path / "src")]
    out = CliRunner().invoke(cli.app, [*args, "--query-log", str(tmp_path / "log.jsonl")])
    assert out.exit_code == 0, out.exception
    assert "sum" in json.loads(out.output)["chunk_id"]


def test_G12_rescreen_redacts_the_header_that_ties_the_name_last(monkeypatch, embedder, tmp_path):
    monkeypatch.setenv("ERASURE_PROOF_SUPPRESSION_KEYS", "1:" + "ab" * 32)
    monkeypatch.setattr(qdrant_mod, "UPSERT_BATCH", 1)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    q = _docs(
        embedder,
        Chunk("d#0", "d", None, f"From: {EMAIL}"),
        Chunk("d#1", "d", None, "Mr. Hernandez was charged twice."),
    )
    real, calls = q.client.upsert, []

    def second_call_dies(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(q.client, "upsert", second_call_dies)
        with pytest.raises(KeyboardInterrupt):
            rescreen.rescreen(q, embedder, sl.gates(), apply=True)
    rescreen.rescreen(q, embedder, sl.gates(), apply=True)
    assert not any("Hernandez" in c.text for c in q.iter_chunks())


# ---- T18: doctor notices a local Qdrant that the whole network can reach -------------------------


@pytest.fixture
def listening(monkeypatch):
    """A real listener; 127.0.0.2 stands in for this computer's address on the network."""
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    monkeypatch.setattr(doctor, "_network_address", lambda: "127.0.0.2")
    open_sockets = []

    def listen(address: str) -> str:
        s = socket.create_server((address, 0))
        open_sockets.append(s)
        return f"http://localhost:{s.getsockname()[1]}"

    yield listen
    for s in open_sockets:
        s.close()


def test_T18_a_local_qdrant_open_to_the_network_without_a_key_is_flagged(listening):
    check = doctor.qdrant_security(listening("127.0.0.2"))
    assert check.status == "warn"
    assert "network" in check.detail and "127.0.0.1:6333:6333" in check.fix


def test_T18_a_qdrant_only_this_computer_can_reach_is_fine(listening):
    assert doctor.qdrant_security(listening("127.0.0.1")).status == "ok"


def test_T18_an_exposed_qdrant_that_asks_for_a_key_is_fine(monkeypatch, listening):
    monkeypatch.setenv("QDRANT_API_KEY", "k")
    check = doctor.qdrant_security(listening("127.0.0.2"))
    assert check.status == "ok"  # this computer's own traffic never leaves it


def test_T18_a_computer_without_a_network_is_fine(monkeypatch, listening):
    url = listening("127.0.0.2")
    monkeypatch.setattr(doctor, "_network_address", lambda: None)
    assert doctor.qdrant_security(url).status == "ok"


# ---- G18: "compacted" means no segment still holds a deleted point --------------------------------


class _Segments:
    """Qdrant's optimizer as measured on 1.20.2: vacuum skips a segment under 100 points, merging
    takes the smallest segments first, and changing where vectors or payloads are stored rewrites
    them all."""

    def __init__(self, *segments, shows_segments=True):
        self.segments = [list(s) for s in segments]  # [live points, deleted points]
        self.shows_segments, self.rewrites = shows_segments, 0
        self.on_disk, self.on_disk_payload = None, True
        self.optimizer = types.SimpleNamespace(
            deleted_threshold=0.3, vacuum_min_vector_number=500, default_segment_number=4
        )
        self.http = types.SimpleNamespace(service_api=types.SimpleNamespace(api_client=self))

    def get_collection(self, name):
        vectors = types.SimpleNamespace(size=8, on_disk=self.on_disk)
        params = types.SimpleNamespace(vectors=vectors, on_disk_payload=self.on_disk_payload)
        config = types.SimpleNamespace(optimizer_config=self.optimizer, params=params)
        return types.SimpleNamespace(status="green", config=config)

    def update_collection(
        self, name, optimizers_config=None, vectors_config=None, collection_params=None
    ):
        if vectors_config or collection_params:
            if vectors_config:
                self.on_disk = vectors_config[""].on_disk
            else:
                self.on_disk_payload = collection_params.on_disk_payload
            self.segments = [[n, 0] for n, _ in self.segments]
            self.rewrites += 1
            return
        old, new = self.optimizer, optimizers_config.model_dump(exclude_none=True)
        self.optimizer = types.SimpleNamespace(**(vars(old) | new))
        for s in self.segments:
            if s[1] and s[0] >= max(100, self.optimizer.vacuum_min_vector_number):
                s[1] = 0
        target = new.get("default_segment_number")
        while target and len(self.segments) > target:
            a, b, *rest = sorted(self.segments)
            self.segments = [[a[0] + b[0], 0], *rest]

    def request(self, *, type_, method, url, params):
        assert (type_, method, url) == (dict, "GET", "/telemetry")
        segments = [{"info": {"num_points": n, "num_deleted_vectors": d}} for n, d in self.segments]
        local = {"segments": segments} if self.shows_segments else None
        shards = [{"id": 0, "local": local, "remote": []}]
        found = [{"id": "documents", "shards": shards}]
        return {"result": {"collections": {"collections": found}}}


@pytest.fixture
def compacted(monkeypatch):
    monkeypatch.setattr("erasure_proof.stores.qdrant.time.sleep", lambda s: None)
    monkeypatch.setattr(QdrantStore, "on_server", True)

    def run(server):
        return compaction(QdrantStore(server, "documents"))

    return run


@pytest.mark.parametrize(
    "segments",
    [
        [(2, 1)],  # one small segment: neither vacuum nor merging touches it
        [(0, 0), (0, 0), (2, 1)],
        [(31, 1), (64, 0), (64, 0)],
        [(5000, 1), (5000, 0), (20, 3)],
    ],
)
def test_G18_a_small_segment_is_rewritten_too(compacted, segments):
    server = _Segments(*segments)
    assert compacted(server) == (True, "compacted")
    assert sum(d for _, d in server.segments) == 0
    kept = server.optimizer
    assert (kept.deleted_threshold, kept.vacuum_min_vector_number) == (0.3, 500)
    assert kept.default_segment_number == 4 and server.on_disk_payload is True
    # Qdrant refuses a snapshot whose vector settings differ, and "unset" can't be put back.
    assert server.on_disk is None


def test_G18_a_large_collection_is_not_rewritten_whole(compacted):
    server = _Segments((500_000, 1), (500_000, 0), (20, 3))
    compacted(server)
    assert server.rewrites == 0


def test_G18_segments_that_keep_deleted_points_are_not_called_compacted(compacted):
    server = _Segments((2, 1))
    server.update_collection = lambda *a, **k: None  # an optimizer that does nothing
    done, text = compacted(server)
    assert not done and "1 deleted" in text


def test_G18_a_server_that_hides_its_segments_is_not_called_checked(compacted):
    done, text = compacted(_Segments((5000, 1), shows_segments=False))
    assert done and "not checked" in text


def test_G18_the_cache_does_not_claim_a_check_that_never_happened(monkeypatch):
    monkeypatch.setattr("erasure_proof.stores.qdrant.time.sleep", lambda s: None)
    monkeypatch.setattr(QdrantStore, "on_server", True)
    server = _Segments((5000, 1), shows_segments=False)
    server.collection_exists = lambda name: True
    done, text = compaction(SemanticCache(server, "documents"))
    assert done and "not checked" in text


def test_G12_a_slow_server_gets_more_than_the_clients_five_seconds(monkeypatch):
    given = {}
    monkeypatch.setattr(qdrant_mod, "QdrantClient", lambda **kwargs: given.update(kwargs))
    QdrantStore.connect("http://localhost:6333")
    assert given.get("timeout", 5) >= 30
