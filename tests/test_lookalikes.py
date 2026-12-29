"""An email with "_" before it, and identifiers cut by a line break or dashes.

"_george@example.net" is another person's address, or George's in Markdown italics. Nothing in the
text says which, so a person is asked. All people are made up.
"""

import json

import pytest
from typer.testing import CliRunner

from erasure_proof import cli, report
from erasure_proof.find.content import find_in_text
from erasure_proof.pipeline import erase_person
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.suppress import SuppressionList, screen

EMAIL, OTHER = "george@example.net", "_george@example.net"
PHONE, IBAN = "+49 151 2215279", "DE67356200000012345678"
GEORGE = Profile(emails=[EMAIL], phones=[PHONE], ibans=[IBAN], customer_ids=["P01"])
OWNED = Chunk("t1#0", "t1", "P01", "The parcel arrived broken.")


def _docs(embedder, *texts: str) -> QdrantStore:
    s = QdrantStore.connect(":memory:", collection="documents")
    s.recreate(embedder.dim)
    chunks = [OWNED, *(Chunk(f"n{i}#0", f"n{i}", None, t) for i, t in enumerate(texts))]
    s.upsert(chunks, embedder.embed([c.text for c in chunks]))
    return s


def _texts(store) -> list[str]:
    return sorted(c.text for c in store.iter_chunks())


@pytest.mark.parametrize("text", [f"Mail {OTHER} now", f"Mail {OTHER}_ now", f"See {OTHER}_backup"])
def test_an_underscore_before_the_email_waits_for_a_person(embedder, text):
    q = _docs(embedder, text)
    run = erase_person(GEORGE, [q], q, embedder)
    assert _texts(q) == [text] and report.status(run) == "complete_pending_review"


@pytest.mark.parametrize("beside", [PHONE, IBAN, "customer P01"])
def test_his_phone_iban_or_id_in_the_same_record_says_it_is_him(embedder, beside):
    q = _docs(embedder, f"Mail {OTHER}, {beside}")
    run = erase_person(GEORGE, [q], q, embedder)
    assert OTHER not in _texts(q)[0] and report.status(run) == "complete"


def test_his_usual_email_in_the_same_record_does_not(embedder):
    q = _docs(embedder, f"From {EMAIL} to {OTHER}")
    run = erase_person(GEORGE, [q], q, embedder)
    assert _texts(q) == [f"From [EMAIL] to {OTHER}"]
    assert report.status(run) == "complete_pending_review"


def test_his_phone_elsewhere_in_the_document_does_not(embedder):
    q = _docs(embedder)
    chunks = [Chunk("d#0", "d", None, f"Call {PHONE}"), Chunk("d#1", "d", None, f"Cc {OTHER}")]
    q.upsert(chunks, embedder.embed([c.text for c in chunks]))
    erase_person(GEORGE, [q], q, embedder)
    assert _texts(q) == ["Call [PHONE]", f"Cc {OTHER}"]


@pytest.mark.parametrize(
    "text", ["george_@example.net", "x_george@example.net", "a._george@example.net"]
)
def test_a_clearly_different_address_is_nobodys_question(text):
    assert find_in_text(f"Mail {text} now", GEORGE) == []


@pytest.mark.parametrize("text", [f"{EMAIL}_backup", f"{EMAIL}_"])
def test_an_underscore_after_the_domain_ends_the_address(embedder, text):
    q = _docs(embedder, f"file {text}")
    run = erase_person(GEORGE, [q], q, embedder)
    assert EMAIL not in _texts(q)[0] and report.status(run) == "complete"


def test_a_longer_domain_before_an_underscore_is_still_another_address():
    assert find_in_text(f"file {EMAIL}.br_backup", GEORGE) == []


@pytest.mark.parametrize(
    "text",
    [
        "+49 151\n2215279",
        "0151 /\r\n  2215279",
        "0151,221,5279",
        "+49,151,2215279",
        "0151, 221.52-79",
        "0151_221_5279",
        "0151 -- 221 -- 5279",
        "0151 --- 221 — 5279",
        "+49_151_2215279",
        "DE67-3562-0000-0012-3456-78",
        "DE67 3562 0000\n0012 3456 78",
        "DE67 3562 0000 \r\n 0012 3456 78",
        "DE67.3562.0000.0012.3456.78",
        "DE67,3562,0000,0012,3456,78",
        "DE67.3562-0000,0012 3456.78",
        "DE67/3562/0000/0012/3456/78",
        "DE67_3562_0000_0012_3456_78",
        "DE67 - 3562 - 0000 - 0012 - 3456 - 78",
        "DE67 -- 3562 / 0000 , 0012 _ 3456 (78",
    ],
)
def test_a_number_cut_by_a_line_break_or_dashes_is_found(monkeypatch, tmp_path, text):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    (m,) = find_in_text(f"Use {text} now", GEORGE)
    assert m.text == text
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(GEORGE)
    s = screen([Chunk("n#0", "n", None, f"Use {text} now")], sl.gates())
    assert text not in s.index[0].text


@pytest.mark.parametrize("sep", [*" .,-/_", " - ", " -- "])
def test_an_iban_can_be_given_with_any_of_its_separators(sep):
    given = Profile(ibans=[sep.join(["DE67", "3562", "0000", "0012", "3456", "78"])])
    assert given.match(IBAN) and find_in_text(f"Pay {IBAN}.", given)[0].text == IBAN


@pytest.mark.parametrize("sep", [*" .,-/_", " - ", " -- "])
def test_a_phone_can_be_given_with_any_of_its_separators(sep):
    given = Profile(phones=[sep.join(["0151", "221", "5279"])])
    assert given.match(PHONE) and find_in_text(f"Call {PHONE}, please", given)[0].text == PHONE


def test_amounts_and_lists_of_numbers_are_not_a_phone():
    text = "0151,221,527 and 0151,221,52790 and 10151,221,5279 and 151,221,5279"
    assert find_in_text(text, GEORGE) == []


@pytest.mark.parametrize("sep", [":", "|", " | ", "*", "·", '","', "\n- ", "\n> "])
@pytest.mark.parametrize(
    "parts", [["DE67", "3562", "0000", "0012", "3456", "78"], ["0151", "221", "5279"]]
)
def test_any_other_sign_between_the_digits_is_the_same(embedder, sep, parts):
    q = _docs(embedder, f"Use {sep.join(parts)} now")
    run = erase_person(GEORGE, [q], q, embedder)
    assert not any(parts[1] in t for t in _texts(q)) and report.status(run) == "complete"


IN_WORDS = [
    "null eins fünf eins, zwei zwei eins, fünf zwei sieben neun",
    "Null Eins Fuenf Eins zwo zwo eins funf zwei sieben neun",
    "zero one five one two two one five two seven nine",
    "oh one five one - double two one - five two seven nine",
    "0151 zwei zwei eins 5279",
    "nulleinsfünfeins zweizweieins fünfzweisiebenneun",
    "null eins einundfünfzig, zweiundzwanzig, fünfzehn, siebenundzwanzig, neun",
    "zero one fifty-one twenty two fifteen twenty-seven nine",
    "plus neunundvierzig eins fünf eins zwei zwei eins fünf zwei sieben neun",
    "null null vier neun eins fünf eins zwei zwei eins fünf zwei sieben neun",
    (
        "DE siebenundsechzig fünfunddreißig zweiundsechzig null null null null null null zwölf "
        "vierunddreißig sechsundfünfzig achtundsiebzig"
    ),
    "DE67 3562 zero zero zero zero 0012 three four five six seventy-eight",
]


@pytest.mark.parametrize("text", [*IN_WORDS, "00 49 151 2215279", "+ 49 151 2215279"])
def test_a_number_in_words_is_the_same_number(monkeypatch, tmp_path, embedder, text):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    (m,) = find_in_text(f"Use {text} now", GEORGE)
    assert m.text == text
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(GEORGE)
    screened = screen([Chunk("n#0", "n", None, f"Use {text} now")], sl.gates())
    assert text not in screened.index[0].text
    q = _docs(embedder, f"Use {text} now")
    run = erase_person(GEORGE, [q], q, embedder)
    assert not any(text in t for t in _texts(q)) and report.status(run) == "complete"


@pytest.mark.parametrize("text", IN_WORDS)
def test_a_number_can_be_given_in_words(text):
    given = Profile(ibans=[text]) if text.startswith("DE") else Profile(phones=[text])
    plain = IBAN if text.startswith("DE") else PHONE
    assert [m.text for m in find_in_text(f"Use {plain}.", given)] == [plain]


def test_one_wrong_word_is_another_number():
    text = "null eins fünf eins zwei zwei eins fünf zwei sieben acht"
    assert find_in_text(text, GEORGE) == []
    assert find_in_text(text.replace("sieben acht", "sieben"), GEORGE) == []


def test_number_words_never_become_an_id_an_email_or_a_name():
    p = Profile(customer_ids=["A10"], emails=["1@example.net"], first_name="Ann", last_name="Lee")
    text = "a ten percent discount for one@example.net, call 0151 2215270 or 0151 2215271"
    assert find_in_text(text, p) == []


@pytest.mark.parametrize("text", [IN_WORDS[2], IN_WORDS[0], IN_WORDS[8]])
def test_a_followup_note_with_a_phone_in_words_is_refused(text):
    assert report._looks_personal(text)


def test_a_plus_starts_a_new_number():
    assert find_in_text("0151+2215279", GEORGE) == []


@pytest.mark.parametrize("day", range(10, 32))
def test_a_followup_note_with_a_date_is_not_an_iban(day):
    for who in ("Acme", "Hosting GmbH", "Backup Ltd", "Mailer"):
        note = f"on {day} December we told the processor {who} about it"
        assert not report._looks_personal(note)


def test_every_character_must_still_fit_with_the_rarer_separators():
    text = "0151_221_527 and 0151_221_52790, DE67/3562/0000/0012/3456/79, DE67 - 3562 - 0000"
    assert find_in_text(text, GEORGE) == []


@pytest.mark.parametrize("sep", ["", *" .,-/_", " - ", " -- "])
@pytest.mark.parametrize(
    "parts", [["DE67", "3562", "3012", "3836", "0777", "67"], ["+49", "151", "221", "5279"]]
)
def test_a_followup_note_with_an_iban_or_phone_is_refused(sep, parts):
    assert report._looks_personal(f"told {sep.join(parts)} today")


def test_a_followup_note_with_a_snapshot_name_is_not_refused():
    assert not report._looks_personal("deleted documents-5520-2026-12-28-10-15-00.snapshot")


def test_the_start_screen_says_how_an_iban_or_phone_may_be_written():
    out = CliRunner().invoke(cli.app, [], env={"COLUMNS": "200"}).output
    assert (
        "DE67 3562, DE67-3562, DE67.3562, DE67,3562, DE67/3562 and DE67_3562 are the same IBAN"
        in out
    )
    assert "0151 221, 0151-221, 0151.221, 0151,221, 0151/221 and 0151_221 are the same phone" in out


def test_the_start_screen_says_that_words_count_too():
    out = CliRunner().invoke(cli.app, [], env={"COLUMNS": "200"}).output
    want = "Numbers in words count too: null eins fünf eins, zero one five one"
    assert want in " ".join(out.split())


def test_numbers_on_two_lines_are_not_one_unless_every_digit_fits():
    assert find_in_text("0151\n2215270\nDE67\n3562", GEORGE) == []


def test_the_upload_gate_lists_the_similar_email_for_a_person(monkeypatch, tmp_path):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(GEORGE)
    texts = [f"Mail {OTHER} now", f"From {EMAIL} to {OTHER}", f"file {EMAIL}_backup"]
    s = screen([Chunk(f"n{i}#0", f"n{i}", None, t) for i, t in enumerate(texts)], sl.gates())
    assert [c.text for c in s.index] == [
        texts[0],
        f"From [EMAIL] to {OTHER}",
        "file [EMAIL]_backup",
    ]
    assert s.review == ["n0#0", "n1#0"]


# ---- the question ------------------------------------------------------------------------------


@pytest.fixture
def erase(monkeypatch, embedder, tmp_path):
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda: embedder)
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    monkeypatch.delenv("ERASURE_PROOF_CONTENT_KEY", raising=False)

    def run(store, *extra, answers=None):
        monkeypatch.setattr(QdrantStore, "connect", classmethod(lambda cls, url=None, c="": store))
        monkeypatch.setattr(cli, "_interactive", lambda: answers is not None)
        args = ["erase", "--email", EMAIL, "--customer-id", "P01", "--ticket", "T-1"]
        args += ["--query-log", str(tmp_path / "log.jsonl"), "--report-dir", str(tmp_path / "r")]
        args += ["--suppression", str(tmp_path / "s.jsonl"), *extra]
        return CliRunner().invoke(cli.app, args, input=answers, env={"COLUMNS": "400"})

    return run


def _entries(tmp_path) -> list[dict]:
    (path,) = (tmp_path / "r").glob("*.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_yes_erases_the_similar_email_too(erase, embedder, tmp_path):
    q = _docs(embedder, f"Mail {OTHER} now")
    out = erase(q, "--apply", answers="y\ny\n")
    assert out.exit_code == 0, out.output
    assert OTHER in out.output and EMAIL in out.output and "different people" in out.output
    assert _texts(q) == ["Mail [EMAIL] now"]
    entries = _entries(tmp_path)
    assert entries[-1]["data"]["status"] == "complete"
    (asked,) = [e["data"] for e in entries if e["type"] == "similar_email"]
    assert asked["decision"] == "this person"
    again = screen(
        [Chunk("n#0", "n", None, f"Hi {OTHER}")], SuppressionList(tmp_path / "s.jsonl").gates()
    )
    assert again.redacted == ["n#0"]


def test_no_keeps_the_other_person_and_is_a_decision(erase, embedder, tmp_path):
    q = _docs(embedder, f"Mail {OTHER} now")
    out = erase(q, "--apply", answers="n\ny\n")
    assert out.exit_code == 0, out.output
    assert _texts(q) == [f"Mail {OTHER} now"]
    entries = _entries(tmp_path)
    assert entries[-1]["data"]["status"] == "complete"
    (asked,) = [e["data"] for e in entries if e["type"] == "similar_email"]
    assert asked["decision"] == "another person"
    assert "george" not in json.dumps(entries)


def test_just_pressing_enter_means_no(erase, embedder):
    q = _docs(embedder, f"Mail {OTHER} now")
    erase(q, "--apply", answers="\ny\n")
    assert _texts(q) == [f"Mail {OTHER} now"]


def test_no_to_the_last_question_changes_nothing(erase, embedder, tmp_path):
    q = _docs(embedder, f"Mail {OTHER} now")
    out = erase(q, "--apply", answers="y\nn\n")
    assert out.exit_code == 1 and _texts(q) == sorted([f"Mail {OTHER} now", OWNED.text])


@pytest.mark.parametrize("extra", [[], ["--yes"]])
def test_a_script_is_not_asked_and_told_what_to_do(erase, embedder, tmp_path, extra):
    q = _docs(embedder, f"Mail {OTHER} now")
    out = erase(q, "--apply", *extra)
    assert out.exit_code == 0, out.output
    assert _texts(q) == [f"Mail {OTHER} now"]
    assert _entries(tmp_path)[-1]["data"]["status"] == "complete_pending_review"
    assert "similar email" in out.output and "george" not in out.output  # its output may be a log


def test_a_dry_run_says_there_will_be_a_question(erase, embedder):
    out = erase(_docs(embedder, f"Mail {OTHER} now"))
    assert "similar email" in out.output


def test_a_run_that_died_after_a_yes_can_be_finished(erase, embedder, monkeypatch, tmp_path):
    q = _docs(embedder, f"Mail {OTHER} now")
    with monkeypatch.context() as m:
        real = q.replace_chunks

        def die(chunks, embedder):
            real(chunks, embedder)
            raise KeyboardInterrupt

        m.setattr(q, "replace_chunks", die)
        assert erase(q, "--apply", answers="y\ny\n").exit_code == 2
    out = erase(q, "--apply", "--yes")  # the similar email is gone, so nobody can be asked again
    assert out.exit_code == 0, out.output
    assert _entries(tmp_path)[-1]["data"]["status"] == "complete"


@pytest.mark.parametrize(
    "text",
    [
        "0170 1234567\n0151 2215279\n0160 7654321",
        "0170 1234567 0151 2215279",
        "Order AB12-34567890\nDE67 3562 0000 0012 3456 78",
        "FR14-2004-1010-0505\nDE67-3562-0000-0012-3456-78",
    ],
)
def test_the_gate_sees_a_number_below_another_one(monkeypatch, tmp_path, text):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(GEORGE)
    (m,) = find_in_text(text, GEORGE)
    (g,) = sl.gates()[0].matches(text)
    assert (g.start, g.end) == (m.start, m.end)


def test_a_similar_email_is_not_a_name():
    assert find_in_text("the george example net", GEORGE) == []
    assert GEORGE.weak_variants == []


@pytest.mark.parametrize("written", ["&#95;george@example.net", "_george&#64;example.net"])
@pytest.mark.parametrize("answer", ["y", "n"])
def test_the_question_shows_an_escaped_address_as_it_reads(erase, embedder, written, answer):
    q = _docs(embedder, f"Mail {written} now")
    out = erase(q, "--apply", answers=f"{answer}\ny\n")
    assert out.exit_code == 0, out.output
    assert f"Also found:          {OTHER}" in out.output
    assert _texts(q) == ["Mail [EMAIL] now" if answer == "y" else f"Mail {written} now"]


def test_no_holds_even_beside_his_phone(erase, embedder):
    # Asked about one record, the answer is about the address: it counts in every record.
    texts = [f"Mail {OTHER} now", f"Mail {OTHER} or P01"]
    q = _docs(embedder, *texts)
    assert erase(q, "--apply", answers="n\ny\n").exit_code == 0
    assert _texts(q) == sorted([texts[0], f"Mail {OTHER} or [ID]"])


def test_the_other_persons_address_is_not_put_on_the_suppression_list(erase, embedder, tmp_path):
    q = _docs(embedder, f"Mail {OTHER} now")
    erase(q, "--apply", answers="n\ny\n")
    s = screen(
        [Chunk("n#0", "n", None, f"Hi {OTHER}")], SuppressionList(tmp_path / "s.jsonl").gates()
    )
    assert s.redacted == s.blocked == []


@pytest.mark.parametrize("before", ["x&#95;", "a&#46;", "a&#x2B;", "a&period;", "a&#45;"])
def test_an_html_code_is_part_of_the_address_it_stands_in(monkeypatch, tmp_path, before):
    monkeypatch.delenv("ERASURE_PROOF_SUPPRESSION_KEYS", raising=False)
    sl = SuppressionList(tmp_path / "s.jsonl")
    sl.add(GEORGE)
    text = f"Mail {before}{EMAIL} now"  # "a.george@…": somebody else
    assert find_in_text(text, GEORGE) == [] and sl.gates()[0].matches(text) == []
