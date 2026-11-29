"""Spreading confidence by document (DECISIONS.md 019) and paragraph chunking."""

import pytest

from erasure_proof.find import find
from erasure_proof.ingest import to_chunks
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk
from erasure_proof.suppress import HashedGate, ProfileGate, screen, tokens_for
from tests.test_find import FRED, ListStore

HEADER = Chunk("t#0", "t", None, "From: Fred Hernandez <fred.hernandez@example.net>")
BODY = Chunk("t#1", "t", None, "Mr. Hernandez says the invoice was wrong.")
PRONOUN = Chunk("t#2", "t", None, "He was charged twice and wants a refund.")
NAME_ONLY_DOC = Chunk("n#0", "n", None, "Fred Hernandez joined the call.")

ANNA = Profile(first_name="Anna", last_name="Schmidt", emails=["anna.schmidt@example.org"])


def _by_chunk(hits):
    return {h.chunk_id: h for h in hits}


def test_name_in_sibling_chunk_is_raised_to_high():
    hits = _by_chunk(find(FRED, [ListStore([HEADER, BODY, PRONOUN, NAME_ONLY_DOC])]))
    assert hits["t#1"].confidence == "high" and hits["t#1"].spread
    assert hits["t#0"].confidence == "high" and not hits["t#0"].spread
    assert "t#2" not in hits  # no identifier at all: nothing to raise (measured, not solved)
    assert hits["n#0"].confidence == "review"  # no strong identifier anywhere in that document


def test_spread_off_keeps_the_chunk_rule():
    hits = _by_chunk(find(FRED, [ListStore([HEADER, BODY])], spread=False))
    assert hits["t#1"].confidence == "review"


def test_spread_crosses_stores_by_doc_id():
    file_copy = Chunk("t.txt", "t", None, "Mr. Hernandez says the invoice was wrong.")
    hits = find(FRED, [ListStore([HEADER]), ListStore([file_copy], location="files:x")])
    assert {h.location: h.confidence for h in hits}["files:x"] == "high"


def test_derived_hit_is_not_an_anchor():
    # A cache entry built from a high chunk is high, but must not raise its own doc's names.
    source = Chunk("s#0", "s", None, "fred.hernandez@example.net asked for a refund.")
    cached = Chunk("c1", "c", None, "A: done.", {"derived_from": ["s#0"]})
    sibling = Chunk("c#1", "c", None, "Mr. Hernandez")
    hits = find(FRED, [ListStore([source, cached, sibling])])
    assert _by_chunk(hits)["c#1"].confidence == "review"


@pytest.mark.parametrize("kind", ["plain", "hashed"])
def test_gate_spreads_per_person(kind):
    key = b"\x03" * 32
    people = [FRED, ANNA]
    if kind == "plain":
        gates = [ProfileGate(p) for p in people]
    else:
        gates = [
            HashedGate({k: set(v) for k, v in tokens_for(p, key).items()}, key) for p in people
        ]
    # Fred's email is in the header; Anna is only named in the body of the same document.
    body = Chunk("t#1", "t", None, "Mr. Hernandez and Anna Schmidt discussed the invoice.")
    s = screen([HEADER, body], gates)
    text = {c.chunk_id: c.text for c in s.index}
    assert "[NAME]" in text["t#1"] and "Anna Schmidt" in text["t#1"]
    assert s.review == ["t#1"]  # Anna's name alone stays a review item


def test_paragraph_split_keeps_owner_and_ids():
    doc = {"doc_id": "d1", "owner_id": "P01", "text": "Header\n\nBody one.\n  \nBody two.\n"}
    chunks = to_chunks([doc], split="paragraph")
    assert [c.chunk_id for c in chunks] == ["d1#0", "d1#1", "d1#2"]
    assert [c.text for c in chunks] == ["Header", "Body one.", "Body two."]
    assert {c.owner_id for c in chunks} == {"P01"}
    assert to_chunks([doc])[0].text == doc["text"]  # default unchanged (004)


# ---- review fixes (2026-11-28) ----


def test_remembered_anchor_raises_sibling_after_header_is_redacted():
    redacted_header = Chunk("t#0", "t", None, "From: [NAME] <[EMAIL]>")
    store = ListStore([redacted_header, BODY])
    assert _by_chunk(find(FRED, [store]))["t#1"].confidence == "review"  # anchor gone
    hits = _by_chunk(find(FRED, [store], anchors={"t"}))
    assert hits["t#1"].confidence == "high" and hits["t#1"].spread


def test_verify_fails_on_a_name_left_in_a_remembered_document():
    from erasure_proof.verify import probe_identifiers

    store = ListStore([Chunk("t#0", "t", None, "From: [NAME] <[EMAIL]>"), BODY])
    assert probe_identifiers(FRED, [store])[0].status == "pass"
    assert probe_identifiers(FRED, [store], anchors={"t"})[0].status == "fail"


def test_mixed_salutations_stay_in_review():
    wife = Chunk("t#1", "t", None, "Mrs. Hernandez called back about the invoice.")
    husband = Chunk("t#2", "t", None, "Mr. Hernandez confirmed the address.")
    full = Chunk("t#3", "t", None, "Fred Hernandez signed the form.")
    hits = _by_chunk(find(FRED, [ListStore([HEADER, wife, husband, full])]))
    assert hits["t#1"].confidence == "review" and hits["t#2"].confidence == "review"
    assert hits["t#3"].confidence == "high"  # not a salutation: the full name fits the header


def test_lone_salutation_is_still_spread():
    # The profile has no gender (008), so a single "Mrs." has nothing to disagree with.
    wife = Chunk("t#1", "t", None, "Mrs. Hernandez called back about the invoice.")
    assert _by_chunk(find(FRED, [ListStore([HEADER, wife])]))["t#1"].confidence == "high"


def test_provenance_resolves_against_the_named_store():
    from dataclasses import dataclass

    @dataclass
    class Cache(ListStore):
        derived_location: str = "list:docs"

    docs = ListStore([Chunk("d#0", "d", None, "Fred Hernandez joined.")], location="list:docs")
    other = ListStore([Chunk("d#0", "x", None, "fred.hernandez@example.net")], location="list:x")
    entry = Chunk("c1", "c1", None, "A: ok", {"derived_from": ["d#0"]})
    hits = find(FRED, [docs, other, Cache([entry], location="list:cache")])
    assert {h.chunk_id: h for h in hits if h.source == "derived"}["c1"].confidence == "review"


def test_gate_overlap_check():
    from erasure_proof.find.hits import Hit
    from erasure_proof.suppress import _overlap

    a = Hit("l", "c", "d", "content", "name", "r", (0, 13), "Mr. Hernandez", "high")
    b = Hit("l", "c", "d", "content", "name", "r", (4, 20), "Hernandez Garcia", "review")
    same = Hit("l", "c", "d", "content", "name", "r", (0, 13), "Mr. Hernandez", "review")
    assert _overlap([a], [a, b])
    assert not _overlap([a], [a, same])  # the same span twice is one redaction


# ---- optional gender (008, changed 2026-11-29) ----

FRED_M = Profile(
    first_name="Fred",
    last_name="Hernandez",
    emails=["fred.hernandez@example.net"],
    gender="m",
)


def test_gender_keeps_other_salutation_in_review():
    wife = Chunk("t#1", "t", None, "Mrs. Hernandez called back about the invoice.")
    husband = Chunk("t#2", "t", None, "Mr. Hernandez confirmed the address.")
    hits = _by_chunk(find(FRED_M, [ListStore([HEADER, wife, husband])]))
    assert hits["t#1"].confidence == "review"  # likely a relative: a human decides
    assert hits["t#2"].confidence == "high"  # fits, even though the document is mixed


def test_gender_never_narrows_what_is_found():
    wife = Chunk("w#0", "w", None, "Mrs. Hernandez called.")
    assert "w#0" in _by_chunk(find(FRED_M, [ListStore([wife])]))


def test_gender_is_validated():
    with pytest.raises(ValueError):
        Profile(last_name="Hernandez", gender="x")


def test_hashed_gate_uses_stored_gender(tmp_path):
    from erasure_proof.suppress import SuppressionList

    sl = SuppressionList(tmp_path / "list.jsonl")
    sl.add(FRED_M)
    wife = Chunk("t#1", "t", None, "Mrs. Hernandez called back.")
    s = screen([HEADER, wife], sl.gates())
    assert s.review == ["t#1"]
    assert {c.chunk_id: c.text for c in s.index}["t#1"] == wife.text
