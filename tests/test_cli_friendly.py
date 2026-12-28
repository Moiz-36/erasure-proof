"""The friendlier CLI: `doctor`, one-line errors, and asking before `erase --apply` (020)."""

import sys
from dataclasses import asdict

import pytest
from typer.testing import CliRunner

from erasure_proof import cli, report
from erasure_proof.ingest import index, to_chunks
from erasure_proof.stores.qdrant import QdrantStore

NO_OLLAMA = ["--ollama-url", "http://127.0.0.1:9"]  # refused at once: Ollama only warns


@pytest.fixture
def indexed(monkeypatch, dataset, embedder):
    s = QdrantStore.connect(":memory:", collection="documents")
    index(s, embedder, to_chunks([asdict(d) for d in dataset.documents]))
    monkeypatch.setattr(QdrantStore, "connect", classmethod(lambda cls, url=None, c="x": s))
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda: embedder)
    return s


# ---- doctor ----------------------------------------------------------------------------------


def test_doctor_fails_without_the_collection(monkeypatch, tmp_path):
    monkeypatch.delenv(report.CONTENT_KEY_ENV, raising=False)
    args = ["doctor", "--qdrant-url", ":memory:", "--suppression", str(tmp_path / "s.jsonl")]
    out = CliRunner().invoke(cli.app, [*args, *NO_OLLAMA])
    assert out.exit_code == 1
    assert "missing" in out.output and "erasure-proof index" in out.output
    assert "Not ready" in out.output


def test_doctor_is_ready_with_an_index_and_only_warns_on_optional_parts(
    monkeypatch, indexed, tmp_path
):
    monkeypatch.delenv(report.CONTENT_KEY_ENV, raising=False)
    args = ["doctor", "--suppression", str(tmp_path / "s.jsonl"), *NO_OLLAMA]
    out = CliRunner().invoke(cli.app, args)
    assert out.exit_code == 0, out.output
    assert f"{indexed.count()} chunks" in out.output
    assert "Ready" in out.output and "ollama pull" in out.output  # Ollama: a warning with a fix
    assert "ERASURE_PROOF_CONTENT_KEY not set" in out.output


def test_doctor_fails_on_a_broken_content_key(monkeypatch, indexed, tmp_path):
    monkeypatch.setenv(report.CONTENT_KEY_ENV, "not-hex")
    args = ["doctor", "--suppression", str(tmp_path / "s.jsonl"), *NO_OLLAMA]
    out = CliRunner().invoke(cli.app, args)
    assert out.exit_code == 1 and "not valid hex" in out.output


# ---- friendly errors -------------------------------------------------------------------------


def test_qdrant_down_is_one_line_with_the_fix(monkeypatch, capsys):
    argv = ["erasure-proof", "find", "--email", "a@example.net", "--qdrant-url"]
    monkeypatch.setattr(sys, "argv", [*argv, "http://127.0.0.1:9"])
    monkeypatch.delenv(cli.DEBUG_ENV, raising=False)
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert "Can't reach Qdrant" in err and "Start it: docker run -p 127.0.0.1:6333:6333" in err
    assert "Traceback" not in err


def test_unknown_errors_keep_their_traceback():
    assert cli.friendly(KeyError("x")) is None


# ---- asking before erasing (020) -------------------------------------------------------------


def _erase_args(dataset, tmp_path, *extra):
    p = dataset.planted[0]
    return [
        "erase",
        "--email",
        p.email,
        "--apply",
        "--no-suppress",
        "--report-dir",
        str(tmp_path),
        *extra,
    ]


def test_terminal_is_asked_for_ticket_and_confirmation_and_no_keeps_everything(
    monkeypatch, indexed, dataset, tmp_path
):
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    before = indexed.count()
    out = CliRunner().invoke(cli.app, _erase_args(dataset, tmp_path), input="DSR-5\nn\n")
    assert out.exit_code == 1
    assert "Request ticket ID" in out.output and "under ticket DSR-5" in out.output
    assert "redact" in out.output  # the plan was shown before the question
    assert "Cancelled: nothing changed." in out.output
    assert indexed.count() == before and not list(tmp_path.glob("*.jsonl"))


def test_yes_skips_the_question(monkeypatch, indexed, dataset, tmp_path):
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    email = dataset.planted[0].email
    out = CliRunner().invoke(cli.app, _erase_args(dataset, tmp_path, "--ticket", "DSR-6", "--yes"))
    assert out.exit_code == 0, out.output
    assert "Erase this now" not in out.output and "COMPLETE" in out.output
    assert list(tmp_path.glob("*.jsonl"))  # the report was written
    assert not any(email in c.text for c in indexed.iter_chunks())


def test_scripts_are_never_asked(indexed, dataset, tmp_path):
    # CliRunner's stdin is not a terminal: no prompt, so a missing ticket is an error ...
    assert CliRunner().invoke(cli.app, _erase_args(dataset, tmp_path)).exit_code != 0
    # ... and with a ticket it erases without asking.
    out = CliRunner().invoke(cli.app, _erase_args(dataset, tmp_path, "--ticket", "DSR-7"))
    assert out.exit_code == 0, out.output
    assert "Erase this now" not in out.output
