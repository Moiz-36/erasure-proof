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
