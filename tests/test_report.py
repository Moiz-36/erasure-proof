"""The deletion report (DECISIONS.md 005)."""

import json
from dataclasses import asdict

import pytest
from typer.testing import CliRunner

from benchmark.find_eval import request_profile
from erasure_proof import cli, report
from erasure_proof.ingest import index, to_chunks
from erasure_proof.pipeline import erase_person
from erasure_proof.stores.files import SourceFileStore
from erasure_proof.stores.qdrant import QdrantStore

KEY = b"\x05" * 32


def _identifiers(person):
    return [person.full, person.email, person.phone, person.iban, person.person_id]


@pytest.fixture
def erased(store, embedder, dataset):
    p = dataset.planted[0]
    profile = request_profile(p)
    run = erase_person(profile, [store], store, embedder, content_hash=report.content_hasher(KEY))
    r = report.from_run(
        run, profile, "DSR-2026-0042", vectors_location=store.location, has_content_key=True
    )
    return p, profile, run, r


def test_report_verifies_and_holds_no_identifiers(erased, tmp_path):
    p, _, _run, r = erased
    path = r.write(tmp_path)
    v = report.verify_report(path, expected_root=r.root)
    assert v.ok, v.problems
    assert v.ticket_id == "DSR-2026-0042" and v.root == r.root
    text = path.read_text(encoding="utf-8")
    for ident in _identifiers(p):
        assert ident not in text
        assert ident.lower() not in text.lower()


def test_every_action_has_a_keyed_content_hash_and_point_id(erased):
    _, _, run, r = erased
    actions = [e["data"] for e in r.entries if e["type"] == "action"]
    assert actions and len(actions) == sum(len(x.plan.steps) for x in run.rounds)
    for a in actions:
        assert len(a["content_hash"]) == 64 and "point_id" in a
        assert all("text" not in m for m in a["matches"])  # match type only, never the text


def test_probes_and_gaps_are_recorded(erased):
    _, _, run, r = erased
    probes = {e["data"]["name"] for e in r.entries if e["type"] == "probe"}
    assert {"identifiers", "retrieval"} <= probes
    kinds = {e["data"]["kind"] for e in r.entries if e["type"] == "gap"}
    assert {"below_database", "outside_tool"} <= kinds
    assert r.entries[-1]["type"] == "close" and r.entries[-1]["data"]["complete"] == run.complete


def test_an_edit_breaks_the_chain(erased, tmp_path):
    _, _, _, r = erased
    path = r.write(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    e = json.loads(lines[1])
    e["data"]["action"] = "redact" if e["data"].get("action") == "delete" else "delete"
    lines[1] = json.dumps(e)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    v = report.verify_report(path)
    assert not v.ok and any("hash does not match" in x for x in v.problems)


def test_a_consistent_rewrite_is_caught_only_by_the_sent_root(erased, tmp_path):
    # Whoever can edit the file can recompute every hash (005). Only the root sent out with
    # the confirmation shows it isn't the original.
    _, _, _, r = erased
    forged = report.Report()
    for e in r.entries[:-1]:
        data = dict(e["data"])
        if e["type"] == "action":
            data["action"] = "delete"
        forged.add(e["type"], data, ts=e["ts"])
    forged.close(r.entries[-1]["data"])
    path = forged.write(tmp_path)
    assert report.verify_report(path).ok
    v = report.verify_report(path, expected_root=r.root)
    assert not v.ok and any("not the original" in x for x in v.problems)


def test_closed_report_takes_no_more_entries_and_is_never_rewritten(erased, tmp_path):
    _, _, _, r = erased
    with pytest.raises(report.ReportError, match="follow-up"):
        r.add("event", {"kind": "late"})
    r.write(tmp_path)
    with pytest.raises(report.ReportError, match="never rewritten"):
        r.write(tmp_path)


def test_followup_links_to_the_previous_root(erased, tmp_path):
    _, _, _, r = erased
    first = report.verify_report(r.write(tmp_path), r.root)
    f = report.followup(first, [{"kind": "snapshot_deleted", "ref": "snap-1"}])
    v = report.verify_report(f.write(tmp_path), f.root)
    assert v.ok and v.previous_root == r.root and v.ticket_id == first.ticket_id


def test_an_id_holding_an_identifier_is_replaced(store, embedder, dataset, tmp_path):
    p = dataset.planted[0]
    files = SourceFileStore(tmp_path / "src")
    slug = p.email.split("@")[0]  # "fred.hernandez": a file named after the person
    files.write([(slug, f"Ticket from {p.full} <{p.email}>: refund please.")])
    profile = request_profile(p)
    run = erase_person(profile, [store, files], store, embedder)
    r = report.from_run(run, profile, "DSR-7", vectors_location=store.location)
    assert r.entries[-1]["data"]["ids_replaced"] >= 1
    assert slug not in json.dumps(r.entries)

    # 005.4: with the content key, the company can recompute the replacement and so confirm
    # which file an entry was; without a key the replacement is random and can't be linked.
    def hmac_ids(rep):
        ids = (e["data"].get("chunk_id", "") for e in rep.entries if e["type"] == "action")
        return {c for c in ids if c.startswith("id-hmac:")}

    key = bytes(32)
    a = report.from_run(run, profile, "DSR-7", vectors_location=store.location, id_key=key)
    b = report.from_run(run, profile, "DSR-7", vectors_location=store.location, id_key=key)
    assert hmac_ids(a) and hmac_ids(a) == hmac_ids(b)
    assert not hmac_ids(a) & hmac_ids(r)


def test_report_with_an_identifier_is_refused(dataset):
    profile = request_profile(dataset.planted[0])
    bad = report.start("ticket")
    bad.add("event", {"note": f"asked by {dataset.planted[0].email}"})
    with pytest.raises(report.ReportError):
        report.assert_no_identifiers(bad.entries, profile)


def test_no_key_means_no_content_hashes_and_a_gap(store, embedder, dataset):
    profile = request_profile(dataset.planted[0])
    run = erase_person(profile, [store], store, embedder)
    r = report.from_run(run, profile, "DSR-8", vectors_location=store.location)
    assert all(e["data"]["content_hash"] is None for e in r.entries if e["type"] == "action")
    assert any(e["data"]["kind"] == "no_content_key" for e in r.entries if e["type"] == "gap")


def test_cli_writes_report_and_confirmation(monkeypatch, dataset, embedder, tmp_path):
    s = QdrantStore.connect(":memory:", collection="documents")
    index(s, embedder, to_chunks([asdict(d) for d in dataset.documents]))
    monkeypatch.setattr(cli.QdrantStore, "connect", classmethod(lambda cls, url, c: s))
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda: embedder)
    monkeypatch.setenv(report.CONTENT_KEY_ENV, KEY.hex())
    p = dataset.planted[0]
    runner = CliRunner()
    base = ["erase", "--email", p.email, "--apply", "--no-suppress"]
    assert runner.invoke(cli.app, base).exit_code != 0  # no ticket, no erasure
    out = runner.invoke(cli.app, [*base, "--ticket", "DSR-9", "--report-dir", str(tmp_path)])
    assert out.exit_code == 0, out.output
    path = next(tmp_path.glob("*.jsonl"))
    conf = path.with_suffix(".confirmation.txt").read_text(encoding="utf-8")
    root = conf.split("Root hash: ")[1].split()[0]
    ok = runner.invoke(cli.app, ["verify-report", str(path), "--root", root])
    assert ok.exit_code == 0 and "OK" in ok.output
    bad = runner.invoke(cli.app, ["verify-report", str(path), "--root", "0" * 64])
    assert bad.exit_code == 1 and "not the original" in bad.output
