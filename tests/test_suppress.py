"""Physical deletion (017) and the re-ingestion gate (018)."""

import json
import os

import pytest

from benchmark.reingest import run as reingest
from erasure_proof.ingest import add, index, to_chunks
from erasure_proof.pipeline import erase_person
from erasure_proof.records import Chunk
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.suppress import (
    HashedGate,
    ProfileGate,
    SuppressionList,
    screen,
    tokens_for,
)
from tests.test_find import FRED

KEY = b"\x02" * 32

OWNED = Chunk("t1#0", "t1", "P01", "Ticket from Fred Hernandez: charged twice.")
MENTION = Chunk("m1#0", "m1", "E01", "Escalated by fred.hernandez@example.net, tel 0151 2215279.")
NAME_ONLY = Chunk("n1#0", "n1", "E01", "Meeting: Fred Hernandez asked about the export.")
GROUPED_IBAN = Chunk("i1#0", "i1", "E01", "Refund to IBAN DE67 3562 3012 3836 0777 67 today.")
OTHER = Chunk("o1#0", "o1", "E02", "Release 2.1: faster PDF upload. Contact anna@example.org.")


def _gates(kind):
    if kind == "plain":
        return [ProfileGate(FRED)]
    return [HashedGate({k: set(v) for k, v in tokens_for(FRED, KEY).items()}, KEY)]


@pytest.mark.parametrize("kind", ["plain", "hashed"])
def test_gate_blocks_redacts_and_flags(kind):
    s = screen([OWNED, MENTION, NAME_ONLY, GROUPED_IBAN, OTHER], _gates(kind))
    assert s.blocked == ["t1#0"]  # owner tag: not indexed at all
    assert set(s.redacted) == {"m1#0", "i1#0"}
    assert s.review == ["n1#0"]  # name only: could be a namesake (009)
    indexed = {c.chunk_id: c.text for c in s.index}
    assert indexed["m1#0"] == "Escalated by [EMAIL], tel [PHONE]."
    assert indexed["i1#0"] == "Refund to IBAN [IBAN] today."
    assert indexed["n1#0"] == NAME_ONLY.text and indexed["o1#0"] == OTHER.text


@pytest.mark.parametrize("kind", ["plain", "hashed"])
def test_gate_ignores_namesake_and_lookalikes(kind):
    namesake = Chunk("x1#0", "x1", "X01", "CRM: Fred Hernandez <fred.h@other.example>")
    near = Chunk("x2#0", "x2", "E01", "Mail xfred.hernandez@example.net.au, tel 0151 2215270.")
    s = screen([namesake, near], _gates(kind))
    assert not s.blocked and not s.redacted
    assert s.review == ["x1#0"]  # a name hit is only ever review


@pytest.mark.parametrize("kind", ["plain", "hashed"])
def test_longer_number_is_not_the_persons(kind):
    longer = Chunk("z1#0", "z1", "E01", "Hotline 0151 22152790, IBAN DE67356230123836077767 9")
    s = screen([longer], _gates(kind))
    indexed = {c.chunk_id: c.text for c in s.index}
    assert "22152790" in indexed["z1#0"]  # the phone is someone else's: a longer number
    assert "[IBAN]" in indexed["z1#0"]  # the IBAN is Fred's; " 9" is a separate token


def test_only_the_plain_gate_sees_typos():
    typo = Chunk("y1#0", "y1", "E01", "Call back Fred Hernadnez tomorrow.")
    assert screen([typo], _gates("plain")).review == ["y1#0"]
    assert screen([typo], _gates("hashed")).review == []


def test_hashed_list_holds_no_identifier(tmp_path):
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    raw = (tmp_path / "s.jsonl").read_text(encoding="utf-8").casefold()
    for needle in ("hernandez", "fred", "example.net", "2215279", "de67", "p01"):
        assert needle not in raw
    assert (tmp_path / "s.key").exists()
    assert screen([MENTION], sl.gates()).redacted == ["m1#0"]


def test_hashed_list_without_its_key_refuses(tmp_path):
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(FRED)
    (tmp_path / "s.key").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        sl.gates()


def test_a_plain_entry_is_refused_not_obeyed(tmp_path):
    """T19, changing T12: a list with one stops, because nobody can tell who wrote it."""
    fields = ("first_name", "last_name", "emails", "phones", "ibans", "customer_ids", "gender")
    old = {f: getattr(FRED, f) for f in fields}  # the shape `add(mode="plain")` used to write
    row = {"mode": "plain", "added": "2026-11-27", "profile": old}
    (tmp_path / "s.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="plain entry"):
        SuppressionList(tmp_path / "s.jsonl").gates()


def test_add_indexes_only_what_the_gate_lets_through(embedder):
    store = QdrantStore.connect(":memory:", collection="gate")
    index(store, embedder, [OTHER])
    add(store, embedder, [OWNED, MENTION], _gates("hashed"))
    texts = {c.chunk_id: c.text for c in store.iter_chunks()}
    assert set(texts) == {"o1#0", "m1#0"} and "[EMAIL]" in texts["m1#0"]


def test_reingest_benchmark_gate_beats_hash_list_on_edits(dataset):
    rows = {(r.version, r.gate): r for r in reingest(dataset)}
    assert rows[("identical", "doc-hash")].back == 0
    assert rows[("edited", "doc-hash")].back == rows[("edited", "none")].back
    for version in ("identical", "edited", "edited, untagged"):
        for gate in ("plain", "hashed"):
            r = rows[(version, gate)]
            assert r.back < rows[(version, "none")].back
            assert r.decoy_docs_changed == 0 and r.other_docs_changed == 0
            # Whatever comes back is a name-only mention, left for review on purpose
            assert set(r.back_by_form) <= {
                "standard",
                "typo",
                "reversed",
                "lowercase",
                "surname_only",
                "nickname",
            }


# ---- physical deletion (017) ----


def test_in_memory_store_has_nothing_to_compact(embedder):
    store = QdrantStore.connect(":memory:", collection="mem")
    index(store, embedder, to_chunks([{"doc_id": "d", "owner_id": "P01", "text": "x"}]))
    assert not store.on_server and store.compact() is False and store.snapshots() == []


def test_pipeline_reports_disk_status_for_changed_stores(embedder):
    store = QdrantStore.connect(":memory:", collection="phys")
    index(store, embedder, [OWNED, OTHER])
    run = erase_person(FRED, [store], store, embedder)
    assert run.physical == {store.location: "nothing on disk (in-memory)"}
    assert erase_person(FRED, [store], store, embedder, compact=False).physical == {}


# ---- key versions (018.3, decided 2026-11-29) ----

BODY_WITH_EMAIL = Chunk("k1#0", "k1", "E01", "Escalated by fred.hernandez@example.net.")


def _anna():
    from erasure_proof.profile import Profile

    return Profile(last_name="Schmidt", emails=["anna.schmidt@example.org"])


def test_rotation_keeps_old_entries_matching(tmp_path, monkeypatch):
    from erasure_proof.suppress import KEYS_ENV

    monkeypatch.delenv(KEYS_ENV, raising=False)
    sl = SuppressionList(tmp_path / "list.jsonl")
    assert sl.add(FRED).key_version == "1"
    assert sl.rotate_key() == "2"
    assert sl.add(_anna()).key_version == "2"
    anna_mail = Chunk("k2#0", "k2", "E01", "Sent to anna.schmidt@example.org.")
    s = screen([BODY_WITH_EMAIL, anna_mail], sl.gates())
    assert set(s.redacted) == {"k1#0", "k2#0"}  # v1 and v2 entries both still match


def test_legacy_key_file_is_version_1(tmp_path, monkeypatch):
    from erasure_proof.suppress import KEYS_ENV, Entry

    monkeypatch.delenv(KEYS_ENV, raising=False)
    sl = SuppressionList(tmp_path / "list.jsonl")
    sl.key_path.write_text(KEY.hex(), encoding="utf-8")
    os.chmod(sl.key_path, 0o600)  # T5: a key file others can read is refused
    legacy = Entry("hashed", "2026-11-27", tokens=tokens_for(FRED, KEY))
    sl.path.write_text(json.dumps(legacy.__dict__) + "\n", encoding="utf-8")
    assert screen([BODY_WITH_EMAIL], sl.gates()).redacted == ["k1#0"]


def test_keys_from_environment_and_missing_version(tmp_path, monkeypatch):
    from erasure_proof.suppress import KEYS_ENV

    monkeypatch.setenv(KEYS_ENV, f"1:{KEY.hex()},3:{(b'\x09' * 32).hex()}")
    sl = SuppressionList(tmp_path / "list.jsonl")
    assert sl.add(FRED).key_version == "3"  # newest
    assert not sl.key_path.exists()  # the tool never writes a key it was given
    with pytest.raises(RuntimeError):
        sl.rotate_key()  # rotation happens in the secret store
    monkeypatch.setenv(KEYS_ENV, f"1:{KEY.hex()}")
    with pytest.raises(RuntimeError, match="version 3"):
        sl.gates()
