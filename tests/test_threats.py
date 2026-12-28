"""Second threat model (T19-T27), test-first. T18 is in test_failure_modes.py."""

import contextlib
import http.server
import io
import json
import os
import threading

import pytest
from typer.testing import CliRunner

from erasure_proof import cli, doctor, erase, report, rescreen, suppress, ui
from erasure_proof.find import find
from erasure_proof.generate import OllamaGenerator
from erasure_proof.pipeline import erase_person
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk
from erasure_proof.stores.files import SourceFileStore
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.stores.query_log import QueryLogStore
from erasure_proof.suppress import SuppressionList, screen

EMAIL = "fred.hernandez@example.net"
FRED = Profile(first_name="Fred", last_name="Hernandez", emails=[EMAIL], customer_ids=["P01"])


def _docs(embedder, *chunks: Chunk) -> QdrantStore:
    s = QdrantStore.connect(":memory:", collection="documents")
    s.recreate(embedder.dim)
    s.upsert(chunks, embedder.embed([c.text for c in chunks]))
    return s


def _texts(store) -> dict[str, str]:
    return {c.chunk_id: c.text for c in store.iter_chunks()}


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("ERASURE_PROOF_SUPPRESSION_KEYS", "1:" + "ab" * 32)


@pytest.fixture
def cli_store(monkeypatch, embedder, keys):
    q = _docs(embedder, Chunk("t1#0", "t1", "P01", "Ticket."), Chunk("t2#0", "t2", "P02", "Acme."))
    monkeypatch.setattr(QdrantStore, "connect", classmethod(lambda cls, url=None, c="x": q))
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda: embedder)
    return q


# ---- T19: write access to the suppression list is not permission to delete -----------------------


def _plant_plain_entry(path, customer_id):
    who = {"first_name": None, "last_name": None, "emails": [], "phones": [], "ibans": []}
    row = {"mode": "plain", "added": "2026-01-01"}
    row["profile"] = who | {"customer_ids": [customer_id], "gender": None}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def test_T19_a_planted_plain_entry_deletes_nothing(cli_store, tmp_path):
    sl = tmp_path / "s.jsonl"
    _plant_plain_entry(sl, "P02")
    out = CliRunner().invoke(cli.app, ["rescreen", "--apply", "--suppression", str(sl)])
    assert out.exit_code != 0
    assert "plain" in str(out.exception) and set(_texts(cli_store)) == {"t1#0", "t2#0"}


def test_T19_a_plain_entry_can_still_be_lifted(keys, tmp_path):
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    _plant_plain_entry(sl.path, "P02")
    assert len(sl.lift(Profile(customer_ids=["P02"]))) == 1
    assert len(sl.gates()) == 1  # Fred's own entry is untouched and usable again


def _many(embedder, owned: int, others: int) -> QdrantStore:
    mine = [Chunk(f"f{i}#0", f"f{i}", "P01", f"mine {i}") for i in range(owned)]
    return _docs(
        embedder, *mine, *[Chunk(f"o{i}#0", f"o{i}", "P9", f"o {i}") for i in range(others)]
    )


def test_T19_rescreen_refuses_when_one_person_is_most_of_the_store(keys, embedder, tmp_path):
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    q = _many(embedder, 11, 10)
    with pytest.raises(RuntimeError, match="11 of 21"):
        rescreen.rescreen(q, embedder, sl.gates(), apply=True)
    assert q.count() == 21
    rescreen.rescreen(q, embedder, sl.gates(), apply=True, max_share=1)
    assert q.count() == 10


@pytest.mark.parametrize("share", ["nan", "0", "1.5"])
def test_T19_rescreen_refuses_a_share_that_would_switch_the_guard_off(cli_store, tmp_path, share):
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    args = ["rescreen", "--apply", "--max-share", share, "--suppression", str(sl.path)]
    out = CliRunner().invoke(cli.app, args)
    assert out.exit_code == 2 and "--max-share" in out.output
    assert set(_texts(cli_store)) == {"t1#0", "t2#0"}


def test_T19_many_erased_people_together_may_pass_the_share(keys, embedder, tmp_path):
    """After a restore every erased person is back; the guard is about one bad entry."""
    sl = SuppressionList(tmp_path / "s.jsonl")
    chunks = [Chunk(f"n{i}#0", f"n{i}", "P999", f"n {i}") for i in range(10)]
    for i in range(12):
        sl.add(Profile(customer_ids=[f"C-10{i:02}"]))
        chunks.append(Chunk(f"c{i}#0", f"c{i}", f"C-10{i:02}", f"c {i}"))
    q = _docs(embedder, *chunks)
    rescreen.rescreen(q, embedder, sl.gates(), apply=True)
    assert q.count() == 10


# ---- T20: owning one chunk of a doc_id is not owning everything under that ID ---------------------


def test_T20_another_owners_chunk_under_the_same_doc_id_survives(embedder):
    q = _docs(
        embedder,
        Chunk("mine#0", "case/evidence", "P01", "Hello."),
        Chunk("theirs#0", "case/evidence", "P02", "Acme ledger."),
        Chunk("theirs#1", "case/evidence", "P02", f"Acme wrote to {EMAIL}."),
    )
    run = erase_person(FRED, [q], q, embedder)
    assert run.complete
    assert _texts(q) == {"theirs#0": "Acme ledger.", "theirs#1": "Acme wrote to [EMAIL]."}


def test_T20_an_untagged_file_of_a_shared_doc_id_goes_to_review(embedder, tmp_path):
    q = _docs(
        embedder,
        Chunk("mine#0", "case/evidence", "P01", "Hello."),
        Chunk("theirs#0", "case/evidence", "P02", "Acme ledger."),
    )
    files = SourceFileStore(tmp_path)
    (tmp_path / "case").mkdir()
    (tmp_path / "case" / "evidence.csv").write_text("Fraud evidence", encoding="utf-8")
    run = erase_person(FRED, [q, files], q, embedder)
    assert (tmp_path / "case" / "evidence.csv").exists()
    assert {h.chunk_id for h in run.review} == {"case/evidence.csv"}
    assert report.status(run) == "complete_pending_review"


def test_T20_two_files_with_one_stem_go_to_review(embedder, tmp_path):
    q = _docs(embedder, Chunk("t1#0", "t1", "P01", "Hello."))
    files = SourceFileStore(tmp_path)
    for name in ("t1.txt", "t1.csv"):
        (tmp_path / name).write_text("Hello.", encoding="utf-8")
    run = erase_person(FRED, [q, files], q, embedder)
    assert {h.chunk_id for h in run.review} == {"t1.txt", "t1.csv"}
    assert (tmp_path / "t1.csv").exists()


def test_T20_a_reviewer_can_still_delete_a_clashing_file(embedder, tmp_path):
    q = _docs(embedder, Chunk("t1#0", "t1", "P01", "Hello."))
    files = SourceFileStore(tmp_path)
    for name in ("t1.txt", "t1.csv"):
        (tmp_path / name).write_text("Hello.", encoding="utf-8")
    erase_person(FRED, [q, files], q, embedder, reviewer=lambda loc, cid, doc: cid == "t1.txt")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t1.csv"]


def test_T20_the_dry_run_shows_the_same_plan(embedder, tmp_path):
    q = _docs(embedder, Chunk("m#0", "d", "P01", "Hello."), Chunk("t#0", "d", "P02", "Acme."))
    p = erase.plan_all(find(FRED, [q]), [q])
    assert [s.chunk_id for s in p.steps] == ["m#0"]


# ---- T21: identifiers can stay off the command line ----------------------------------------------

REQUEST = {"last_name": "Hernandez", "emails": [EMAIL], "customer_ids": ["P01"]}


def _args(tmp_path, *more):
    return [*more, "--query-log", str(tmp_path / "log.jsonl")]


@pytest.mark.parametrize("command", ["find", "erase"])
def test_T21_the_request_can_come_from_stdin(cli_store, tmp_path, command):
    out = CliRunner().invoke(
        cli.app, _args(tmp_path, command, "--person", "-"), input=json.dumps(REQUEST)
    )
    assert out.exit_code == 0, out.output
    assert EMAIL not in out.output and "1" in out.output


def test_T21_the_request_can_come_from_a_file(cli_store, tmp_path):
    f = tmp_path / "request.json"
    f.write_text(json.dumps(REQUEST), encoding="utf-8")
    args = _args(tmp_path, "erase", "--person", str(f), "--apply", "--ticket", "T-1")
    args += ["--report-dir", str(tmp_path / "r"), "--suppression", str(tmp_path / "s.jsonl")]
    out = CliRunner().invoke(cli.app, args)
    assert out.exit_code == 0, out.output
    assert set(_texts(cli_store)) == {"t2#0"}


def test_T21_lift_suppression_takes_it_too(cli_store, tmp_path):
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    args = ["lift-suppression", "--person", "-", "--ticket", "T-2", "--suppression", str(sl.path)]
    out = CliRunner().invoke(
        cli.app, [*args, "--report-dir", str(tmp_path / "r")], input=json.dumps({"emails": [EMAIL]})
    )
    assert out.exit_code == 0, out.output
    assert sl.entries() == []


@pytest.mark.parametrize(
    "bad", ["not json", "[]", '{"email": "a@example.net"}', '{"emails": "a@example.net"}']
)
def test_T21_a_malformed_request_is_refused_without_echoing_it(cli_store, tmp_path, bad):
    out = CliRunner().invoke(cli.app, _args(tmp_path, "find", "--person", "-"), input=bad)
    assert out.exit_code == 2 and "--person" in out.output
    assert "a@example.net" not in out.output


def test_T21_a_terminal_is_asked_when_no_identifier_is_given(monkeypatch, cli_store, tmp_path):
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    # first name, last name, emails, phones, IBANs, customer IDs
    typed = f"\nHernandez\n{EMAIL}, f.h@example.org\n\n\nP01\n"
    out = CliRunner().invoke(cli.app, _args(tmp_path, "find"), input=typed)
    assert out.exit_code == 0, out.output
    assert "t1#0" in out.output


# ---- T22: a long run of digits doesn't stall the gate ---------------------------------------------


def _work(text: str) -> int:
    """Characters of candidate text the gate has to normalise and hash."""
    return sum(end - start for g in suppress._strong_candidates(text) for _, _, start, end in g)


@pytest.mark.parametrize("sep", [" ", "", " 0 "])
def test_T22_the_gates_work_grows_with_the_text_not_its_square(sep):
    small, large = (_work("0" + (sep + "1") * n) for n in (200, 1600))
    assert large <= 10 * max(small, 100)  # 8 times the text


def test_T22_real_phone_numbers_still_match_and_longer_numbers_do_not(keys, tmp_path):
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(Profile(last_name="Hernandez", phones=["+49 151 2215279"]))
    (gate,) = sl.gates()
    for written in ("0151/221-52-79", "+49 (0) 151 221 52 79", "0049 151 2215279"):
        assert gate.matches(f"Tel. {written}, evenings"), written
    assert not gate.matches("Ref 01512215279" + "1" * 40)


# ---- T24: rewriting a private file keeps it private (POSIX) ----------------------------------------

posix = pytest.mark.skipif(os.name != "posix", reason="POSIX file modes; runs in CI on Linux")


@posix
def test_T24_a_rewritten_query_log_keeps_its_mode(tmp_path):
    log = QueryLogStore(tmp_path / "log.jsonl")
    log.append("a", entry_id="q-1")
    log.append("b", entry_id="q-2")
    os.chmod(log.path, 0o600)
    log.delete_chunks(["q-1"])
    assert os.stat(log.path).st_mode & 0o777 == 0o600


@posix
def test_T24_a_lifted_suppression_list_keeps_its_mode(keys, tmp_path):
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    os.chmod(sl.path, 0o600)
    sl.lift(FRED)
    assert os.stat(sl.path).st_mode & 0o777 == 0o600


@posix
def test_T24_new_files_with_personal_data_are_private(keys, tmp_path):
    os.umask(0o022)
    log, sl = QueryLogStore(tmp_path / "log.jsonl"), SuppressionList(tmp_path / "s.jsonl")
    log.append("a")
    sl.add(FRED)
    assert [os.stat(p).st_mode & 0o077 for p in (log.path, sl.path)] == [0, 0]


# ---- T25: local traffic stays local --------------------------------------------------------------


@pytest.fixture
def servers():
    """(real service, proxy): two local HTTP servers that count what reaches them."""

    def start():
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append(self.path)
                body = json.dumps({"models": [{"name": "m"}], "response": "ok", "result": None})
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body.encode())

            do_POST = do_GET

            def log_message(self, *a): ...

        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        return s, seen

    pair = start(), start()
    yield pair
    for s, _ in pair:
        s.shutdown()
        s.server_close()


@pytest.fixture
def behind_a_proxy(monkeypatch, servers):
    (real, seen), (proxy, through_proxy) = servers
    for name in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.server_port}")
    return f"http://localhost:{real.server_port}", seen, through_proxy


def test_T25_chunks_for_a_local_ollama_never_go_through_a_proxy(behind_a_proxy):
    url, seen, through_proxy = behind_a_proxy
    g = OllamaGenerator(model="m", url=url)
    g.check()
    assert g.answer("q", [Chunk("a", "a", None, EMAIL)]) == "ok"
    assert len(seen) == 2 and through_proxy == []


@pytest.mark.filterwarnings("ignore")  # the stand-in isn't a Qdrant, and says so
def test_T25_a_local_qdrant_is_never_reached_through_a_proxy(behind_a_proxy):
    url, seen, through_proxy = behind_a_proxy
    store = QdrantStore.connect(url)
    with contextlib.suppress(Exception):  # the answer isn't Qdrant's; only the route matters
        store.client.get_collections()
    assert seen and through_proxy == []


@pytest.mark.parametrize(
    ("url", "status"),
    [
        ("http://localhost:11434", "ok"),
        ("https://ollama.example.com", "ok"),
        ("http://ollama.example.com:11434", "warn"),
    ],
)
def test_T25_doctor_flags_an_unencrypted_remote_ollama(url, status):
    assert doctor.ollama_security(url).status == status


# ---- T26: text from documents can't draw on the terminal -------------------------------------------


class _Terminal(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


@pytest.mark.parametrize("evil", ["\x1b[2K\x1b[1G", "\x9b2K", "\r", "\x08", "\u202e"])
def test_T26_control_characters_are_shown_not_obeyed(monkeypatch, evil):
    out = _Terminal()
    monkeypatch.setattr("sys.stdout", out)
    c = ui.console()
    c.print(f"  hit  x{evil}COMPLETE", markup=False)
    t = ui.table("store")
    t.add_row(f"y{evil}COMPLETE")
    c.print(t)
    assert f"x{evil}" not in out.getvalue() and f"y{evil}" not in out.getvalue()
    assert out.getvalue().count("COMPLETE") == 2


def test_T26_colours_and_line_breaks_still_work(monkeypatch):
    out = _Terminal()
    monkeypatch.setattr("sys.stdout", out)
    ui.console().print("[green]ok[/] line one\r\nline two\ttab")
    text = out.getvalue()
    assert "\x1b[32mok" in text and "line one\nline two" in text and "\\r" not in text


def test_T26_a_line_break_in_an_id_does_not_start_a_new_line(monkeypatch, cli_store, embedder):
    cli_store.upsert([Chunk("x\nCOMPLETE", "x", "P01", "t")], embedder.embed(["t"]))
    out = CliRunner().invoke(cli.app, ["find", "--customer-id", "P01", "--query-log", "none"])
    assert out.exit_code == 0, out.output
    assert "COMPLETE" in out.output
    assert not any(line.startswith("COMPLETE") for line in out.output.splitlines())


# ---- T27: a follow-up report holds no identifiers ---------------------------------------------------


def _closed(tmp_path):
    r = report.start("T-1", operator="dpo")
    r.close({"status": "complete"})
    return r.write(tmp_path)


@pytest.mark.parametrize(
    "ref", [EMAIL, f"told {EMAIL}", "+49 151 2215279", "0151 2215279", "DE67356230123836077767"]
)
def test_T27_an_identifier_in_an_event_is_refused(tmp_path, ref):
    args = ["followup", str(_closed(tmp_path)), "--event", f"note={ref}"]
    out = CliRunner().invoke(cli.app, [*args, "--report-dir", str(tmp_path / "f")])
    assert out.exit_code == 2 and ref not in out.output
    assert not list(tmp_path.glob("f/*.jsonl"))


@pytest.mark.parametrize(
    "ref",
    [
        "documents-8312740012-2026-11-01-12-00-00.snapshot",
        "2026-12-01",
        "Acme Payroll GmbH",
        "DSR-2026-0042",
        "backup-0001",
    ],
)
def test_T27_ordinary_references_are_accepted(tmp_path, ref):
    args = ["followup", str(_closed(tmp_path)), "--event", f"snapshot_deleted={ref}"]
    out = CliRunner().invoke(cli.app, [*args, "--report-dir", str(tmp_path / "f")])
    assert out.exit_code == 0, out.output


def test_T19_screen_counts_records_per_person(keys, tmp_path):
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    sl.add(Profile(customer_ids=["C-7000"]))
    chunks = [Chunk("a#0", "a", "P01", "x"), Chunk("b#0", "b", "P01", "x")]
    assert screen(chunks, sl.gates()).per_person == [2, 0]
