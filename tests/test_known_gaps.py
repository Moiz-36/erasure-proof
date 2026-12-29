"""Spellings Find misses today, run through a whole erasure.

Each one ends "complete" while the identifier is still in the store. `strict` makes a fix
turn the test red until the case is moved to test_properties.py, so the list stays true.
"""

import pytest

from erasure_proof import report
from erasure_proof.ingest import index
from erasure_proof.pipeline import erase_person
from erasure_proof.records import Chunk
from erasure_proof.stores.qdrant import QdrantStore
from tests.test_properties import PERSON

GAPS = {
    "phone with six spaces": "Call 0151      221      5279 now",
    "phone in words with hundreds": "Call null hunderteinundfünfzig zwei zwei eins 5279 now",
    "customer ID in words": "About customer P null eins",
}


def run_erasure(text, embedder):
    store = QdrantStore.connect(":memory:", collection="gaps")
    ticket = Chunk("ticket#0", "ticket", "P01", "Ticket of Jörg Müller, P01")
    index(store, embedder, [ticket, Chunk("other#0", "other", None, text)])
    run = erase_person(PERSON, [store], store, embedder)
    left = {c.chunk_id: c.text for c in store.iter_chunks()}
    return report.status(run), left["other#0"]


def test_control_a_plain_email_is_redacted(embedder):
    status, left = run_erasure("Contact joerg.mueller@example.net today", embedder)
    assert (status, left) == ("complete", "Contact [EMAIL] today")


@pytest.mark.xfail(strict=True, reason="Find misses this spelling")
@pytest.mark.parametrize("text", GAPS.values(), ids=GAPS.keys())
def test_complete_means_the_identifier_is_gone(text, embedder):
    status, left = run_erasure(text, embedder)
    assert status != "complete" or left != text
