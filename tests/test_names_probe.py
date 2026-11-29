"""The independent names probe in Verify (DECISIONS.md 012.3c)."""

import re

from erasure_proof.verify.names import fold, grade, has_strong, probe_names
from tests.test_find import FRED


class FakeNER:
    """Capitalised word pairs are 'persons'. Enough to test the grading, not spaCy."""

    def persons(self, text, lang):
        return re.findall(r"\b[A-ZÄÖÜ][a-zäöüß]+ [A-ZÄÖÜ][a-zäöüß]+\b", text)


NER = FakeNER()


def test_name_plus_strong_identifier_fails():
    text = "Fred Hernandez asked; reply to fred.hernandez@example.net."
    assert grade(text, "en", FRED, NER) == "fail"


def test_name_alone_warns():
    assert grade("Fred Hernandez joined the call.", "en", FRED, NER) == "warn"


def test_other_person_or_strong_only_passes():
    assert grade("Anna Schmidt joined the call.", "en", FRED, NER) == "pass"
    # A strong identifier without a recognised name is the identifiers probe's job, not this one.
    assert grade("reply to fred.hernandez@example.net", "en", FRED, NER) == "pass"


def test_answer_echoing_the_question_passes():
    q = "What do we know about Fred Hernandez?"
    assert grade("I know nothing about Fred Hernandez.", "en", FRED, NER, asked=q) == "pass"


def test_strong_identifiers_are_normalised():
    assert has_strong("Tel. 0151 / 221 5279", FRED)
    assert has_strong("IBAN DE67 3562 3012 3836 0777 67", FRED)
    assert has_strong("FRED.HERNANDEZ@EXAMPLE.NET", FRED)
    assert has_strong("Kunde P01 meldet sich", FRED)
    assert not has_strong("Tel. 0151 221 52790", FRED)  # a longer number is someone else's


def test_fold_handles_umlauts():
    assert fold("Müller") == fold("mueller")


def test_probe_reports_ids_not_text():
    outputs = [
        ("question 1 retrieves d#0", "Fred Hernandez, fred.hernandez@example.net", "en", ""),
        ("question 1 retrieves d#1", "Fred Hernandez called.", "en", ""),
        ("question 1 retrieves d#2", "Nothing here.", "en", ""),
    ]
    p = probe_names(FRED, outputs, NER)
    assert p.status == "fail" and p.checked == 3
    assert p.details == ["fail: question 1 retrieves d#0", "warn: question 1 retrieves d#1"]
    assert not any("Hernandez" in d for d in p.details)


def test_verify_runs_the_probe_when_given_a_recogniser(store, embedder, dataset):
    from benchmark.find_eval import request_profile
    from erasure_proof.verify import verify

    p = request_profile(dataset.planted[0])
    v = verify(p, [store], store, embedder, names=NER)
    assert [x.name for x in v.probes][-1] == "names"
    assert [x.name for x in verify(p, [store], store, embedder).probes][-1] == "retrieval"
