"""The NER comparison's scoring, with a fake recogniser (no spaCy needed)."""

from benchmark.dataset import Appearance, Dataset, Document, Person
from benchmark.ner_eval import evaluate_ner


def person(pid, first, last, decoy=False):
    return Person(
        person_id=pid,
        first=first,
        last=last,
        gender="f",
        email=f"{first}@x.de",
        phone="0151 1",
        iban="DE1",
        lang="de",
        is_decoy=decoy,
    )


class FirstWordIsAPerson:
    """Tags the first two words of every document, whatever they are."""

    name = "fake"

    def persons(self, text, lang):
        end = text.find(" ", text.find(" ") + 1)
        return [(0, end)]


def test_scores_found_exact_and_other_spans():
    ds = Dataset(
        people=[person("P01", "Anna", "Schmidt")],
        staff=[person("S01", "Bea", "Kurz")],
        documents=[
            Document(
                doc_id="d1",
                text="Anna Schmidt rief an.",
                lang="de",
                owner_id="P01",
                doc_type="ticket",
            ),
            Document(
                doc_id="d2",
                text="Release Notiz: Frau Schmidt fragt nach.",
                lang="de",
                owner_id="S01",
                doc_type="note",
            ),
        ],
        appearances=[
            Appearance("d1", "P01", "owner", ["Anna Schmidt"]),
            Appearance("d2", "P01", "mention", ["Frau Schmidt"]),
        ],
    )
    r = evaluate_ner(ds, FirstWordIsAPerson())
    assert r.rate(r.found) == (1, 2)  # d2's span is "Release Notiz:", not the name
    assert r.rate(r.exact) == (1, 2)
    assert r.other_spans == 1 and r.other_sample == ["d2: Release Notiz:"]
