"""The compliance fixes of decision 023, test-first. Each test names the finding it proves fixed."""

from pathlib import Path

from typer.testing import CliRunner

from erasure_proof import cli, report
from erasure_proof.pipeline import erase_person
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk
from erasure_proof.stores.qdrant import QdrantStore

FRED = Profile(first_name="Fred", last_name="Hernandez", emails=["fred.hernandez@example.net"])
OWNED = "Ticket from fred.hernandez@example.net: refund please."
NAME_ONLY = "Mr. Hernandez called again about the invoice."


def _store(embedder, *texts: str) -> QdrantStore:
    s = QdrantStore.connect(":memory:", collection="documents")
    chunks = [Chunk(f"d{i}#0", f"d{i}", None, t) for i, t in enumerate(texts)]
    s.recreate(embedder.dim)
    s.upsert(chunks, embedder.embed([c.text for c in chunks]))
    return s


def _cli(monkeypatch, embedder, store):
    monkeypatch.setattr(QdrantStore, "connect", classmethod(lambda cls, url=None, c="x": store))
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda: embedder)


def _erase(tmp_path: Path, *extra: str):
    args = ["erase", "--first-name", "Fred", "--last-name", "Hernandez"]
    args += ["--email", "fred.hernandez@example.net", "--apply", "--ticket", "DSR-C1"]
    args += ["--report-dir", str(tmp_path / "reports"), "--no-suppress", *extra]
    return CliRunner().invoke(cli.app, args)


# ---- C1: never tell the operator to confirm an erasure that isn't finished ------------------


def test_C1_pending_review_is_its_own_status(embedder):
    s = _store(embedder, OWNED, NAME_ONLY)
    run = erase_person(FRED, [s], s, embedder)
    assert run.complete and run.review  # Verify passed, but a name-only record waits for a human
    r = report.from_run(run, FRED, "DSR-C1", vectors_location=s.location)
    assert r.entries[-1]["data"]["status"] == "complete_pending_review"


def test_C1_with_nothing_pending_the_status_is_still_complete(embedder):
    s = _store(embedder, OWNED)
    run = erase_person(FRED, [s], s, embedder)
    r = report.from_run(run, FRED, "DSR-C1", vectors_location=s.location)
    assert r.entries[-1]["data"]["status"] == "complete"


def test_C1_the_confirmation_says_how_many_records_await_review(embedder):
    s = _store(embedder, OWNED, NAME_ONLY)
    run = erase_person(FRED, [s], s, embedder)
    r = report.from_run(run, FRED, "DSR-C1", vectors_location=s.location)
    text = report.confirmation(r)
    assert "1 record" in text and "review" in text and "follow-up" in text


def test_C1_cli_pending_review_does_not_say_closed_without_the_count(
    monkeypatch, embedder, tmp_path
):
    _cli(monkeypatch, embedder, _store(embedder, OWNED, NAME_ONLY))
    out = _erase(tmp_path)
    assert out.exit_code == 0, out.output
    assert "1 record awaits review" in out.output
    assert next((tmp_path / "reports").glob("*.confirmation.txt")).exists()


def test_C1_cli_incomplete_run_writes_no_confirmation(monkeypatch, embedder, tmp_path):
    _cli(monkeypatch, embedder, _store(embedder, OWNED))
    sources = tmp_path / "src"
    sources.mkdir()
    (sources / "contract.pdf").write_bytes(b"%PDF-1.4 not scanned")  # unscanned -> incomplete
    out = _erase(tmp_path, "--sources", str(sources))
    assert out.exit_code == 0, out.output
    assert "Send the root hash" not in out.output
    assert "don't send a confirmation" in out.output.lower()
    assert not list((tmp_path / "reports").glob("*.confirmation.txt"))
    assert list((tmp_path / "reports").glob("*.jsonl"))  # the report itself is still written


# ---- C5: tell the person that a coded token of them is kept, and why ------------------------


def test_C5_a_suppressed_erasure_says_so_in_the_report_and_the_confirmation(embedder):
    s = _store(embedder, OWNED)
    run = erase_person(FRED, [s], s, embedder)
    r = report.from_run(run, FRED, "DSR-C5", vectors_location=s.location, suppressed=True)
    assert r.entries[0]["data"]["suppressed"] is True
    text = report.confirmation(r)
    assert "suppression" in text.lower() and "can't be read back" in text


def test_C5_without_suppression_the_confirmation_does_not_mention_it(embedder):
    s = _store(embedder, OWNED)
    run = erase_person(FRED, [s], s, embedder)
    r = report.from_run(run, FRED, "DSR-C5", vectors_location=s.location)
    assert r.entries[0]["data"]["suppressed"] is False
    assert "suppression" not in report.confirmation(r).lower()


def test_C5_cli_records_suppression(monkeypatch, embedder, tmp_path):
    monkeypatch.setenv("ERASURE_PROOF_SUPPRESSION_KEYS", "1:" + "ab" * 32)
    _cli(monkeypatch, embedder, _store(embedder, OWNED))
    args = ["erase", "--email", "fred.hernandez@example.net", "--apply", "--ticket", "DSR-C5"]
    args += ["--report-dir", str(tmp_path / "r"), "--suppression", str(tmp_path / "s.jsonl")]
    out = CliRunner().invoke(cli.app, args)
    assert out.exit_code == 0, out.output
    conf = next((tmp_path / "r").glob("*.confirmation.txt")).read_text(encoding="utf-8")
    assert "suppression" in conf.lower()


# ---- C2: a restored snapshot must not bring an erased person back unnoticed ----------------

ANNA_DOC = "Order from anna.berg@example.org, shipped Monday."


def _suppressed(tmp_path, monkeypatch):
    monkeypatch.setenv("ERASURE_PROOF_SUPPRESSION_KEYS", "1:" + "ab" * 32)
    from erasure_proof.suppress import SuppressionList

    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    return sl


def test_C2_rescreen_dry_run_finds_the_restored_person_and_changes_nothing(
    monkeypatch, embedder, tmp_path
):
    from erasure_proof import rescreen

    sl = _suppressed(tmp_path, monkeypatch)
    s = _store(embedder, OWNED, ANNA_DOC)  # as if a pre-erasure snapshot was restored
    found = rescreen.rescreen(s, embedder, sl.gates(), apply=False)
    assert found.redacted == ["d0#0"]  # no owner tag: the gate redacts, like an upload (018)
    assert {c.chunk_id: c.text for c in s.iter_chunks()}["d0#0"] == OWNED  # unchanged


def test_C2_rescreen_apply_removes_the_person_and_keeps_everyone_else(
    monkeypatch, embedder, tmp_path
):
    from erasure_proof import rescreen

    sl = _suppressed(tmp_path, monkeypatch)
    s = _store(embedder, OWNED, ANNA_DOC, "Fred Hernandez <fred.hernandez@example.net> and Anna.")
    rescreen.rescreen(s, embedder, sl.gates(), apply=True)
    left = {c.chunk_id: c.text for c in s.iter_chunks()}
    assert left["d1#0"] == ANNA_DOC  # someone else's record is untouched
    assert all("fred.hernandez@" not in t for t in left.values())


def test_C2_cli_rescreen(monkeypatch, embedder, tmp_path):
    sl = _suppressed(tmp_path, monkeypatch)
    s = _store(embedder, OWNED, ANNA_DOC)
    _cli(monkeypatch, embedder, s)
    base = ["rescreen", "--suppression", str(sl.path)]
    dry = CliRunner().invoke(cli.app, base)
    assert dry.exit_code == 0, dry.output
    assert "1 record" in dry.output and "--apply" in dry.output
    assert any("fred.hernandez@" in c.text for c in s.iter_chunks())  # dry run: unchanged
    done = CliRunner().invoke(cli.app, [*base, "--apply"])
    assert done.exit_code == 0, done.output
    assert all("fred.hernandez@" not in c.text for c in s.iter_chunks())


def test_C2_rescreen_deletes_a_record_the_erased_person_owns(monkeypatch, embedder, tmp_path):
    from erasure_proof import rescreen
    from erasure_proof.suppress import SuppressionList

    monkeypatch.setenv("ERASURE_PROOF_SUPPRESSION_KEYS", "1:" + "ab" * 32)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(Profile(last_name="Hernandez", customer_ids=["C-1042"]))
    s = QdrantStore.connect(":memory:", collection="documents")
    chunks = [Chunk("d0#0", "d0", "C-1042", "Contract notes."), Chunk("d1#0", "d1", None, ANNA_DOC)]
    s.recreate(embedder.dim)
    s.upsert(chunks, embedder.embed([c.text for c in chunks]))
    rescreen.rescreen(s, embedder, sl.gates(), apply=True)
    assert [c.chunk_id for c in s.iter_chunks()] == ["d1#0"]


# ---- C8: recipients told about the erasure (Art. 19) go into a follow-up report --------------


def test_C8_followup_records_a_notified_recipient(monkeypatch, embedder, tmp_path):
    _cli(monkeypatch, embedder, _store(embedder, OWNED))
    assert _erase(tmp_path).exit_code == 0
    first = next((tmp_path / "reports").glob("*.jsonl"))
    args = ["followup", str(first), "--event", "recipient_notified=Acme Payroll GmbH"]
    out = CliRunner().invoke(cli.app, [*args, "--report-dir", str(tmp_path / "f")])
    assert out.exit_code == 0, out.output
    lines = next((tmp_path / "f").glob("*.jsonl")).read_text(encoding="utf-8")
    assert "recipient_notified" in lines and "Acme Payroll GmbH" in lines


def test_C1_cli_summary_line_matches_the_report_status(monkeypatch, embedder, tmp_path):
    _cli(monkeypatch, embedder, _store(embedder, OWNED, NAME_ONLY))
    out = _erase(tmp_path)
    assert "COMPLETE, PENDING REVIEW" in out.output  # not a bare "COMPLETE" (C1)
