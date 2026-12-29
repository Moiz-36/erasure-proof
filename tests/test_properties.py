"""Properties that must hold for any text, not only the examples someone thought of.

Hypothesis generates the surrounding text and the spelling, and shrinks a failure to the
smallest input that shows it.
"""

import json
from pathlib import Path

from hypothesis import assume, given
from hypothesis import strategies as st

from erasure_proof.erase import PLACEHOLDER, redact
from erasure_proof.find import hits_for
from erasure_proof.find.content import find_in_text
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk
from erasure_proof.report import verify_report

EXAMPLE = Path(__file__).parent.parent / "docs" / "example-report.jsonl"
EXAMPLE_LINES = EXAMPLE.read_text(encoding="utf-8").splitlines()
EXAMPLE_ROOT = json.loads(EXAMPLE_LINES[-1])["hash"]

PERSON = Profile(
    first_name="Jörg",
    last_name="Müller",
    emails=["joerg.mueller@example.net"],
    phones=["+49 151 2215279"],
    ibans=["DE67356200000012345678"],
    customer_ids=["P01"],
)
EMAIL, IBAN = PERSON.emails[0], PERSON.ibans[0]

# Text around a mention: anything, but separated from it by a space, as in a real sentence.
surrounding = st.text(max_size=60)
separator = st.sampled_from(["", " ", "-", "/", ".", ",", "_", " - ", " -- "])


def random_case(s: str) -> st.SearchStrategy[str]:
    return st.lists(st.booleans(), min_size=len(s), max_size=len(s)).map(
        lambda up: "".join(c.upper() if u else c.lower() for c, u in zip(s, up, strict=True))
    )


@st.composite
def phone(draw) -> str:
    prefix = draw(st.sampled_from(["+49", "0049", "0", "+49 (0)"]))
    digits = "1512215279"
    seps = draw(st.lists(separator, min_size=len(digits), max_size=len(digits)))
    return prefix + "".join(s + d for s, d in zip(seps, digits, strict=True))


@st.composite
def zero_width_email(draw) -> str:
    i = draw(st.integers(1, len(EMAIL) - 1))
    return EMAIL[:i] + draw(st.sampled_from(["\u200b", "\u200d", "\ufeff", "\u00ad"])) + EMAIL[i:]


mention = st.one_of(
    random_case(EMAIL),
    zero_width_email(),
    phone(),
    st.just("/u?tel=%2B491512215279"),
    st.sampled_from([IBAN, "DE67 3562 0000 0012 3456 78", IBAN.lower()]),
    st.sampled_from(
        [
            "DE67-3562-0000-0012-3456-78",
            "DE67.3562,0000.0012.3456.78",
            "DE67 3562 0000\n0012 3456 78",
            "DE67/3562/0000/0012/3456/78",
            "DE67 - 3562 - 0000 - 0012 - 3456 - 78",
        ]
    ),
    st.sampled_from(
        [
            f"{EMAIL}_backup",
            f"_{EMAIL}_",
            "+49 151\n2215279",
            "0151,221,5279",
            "null eins fünf eins 221 fifty-two seventy-nine",
        ]
    ),
    st.sampled_from(["P01", "p01", "P-01", "P 01"]),
    st.sampled_from(["Jörg Müller", "Joerg Mueller", "Jorg Muller", "Müller, Jörg", "J. Müller"]),
)


def erase_text(text: str) -> str:
    hits = hits_for("test", Chunk("c", "d", text, None), None, find_in_text(text, PERSON))
    out = redact(text, hits)
    assert out is not None
    return out


@given(surrounding, mention, surrounding)
def test_every_spelling_is_found_in_any_text(before, written, after):
    text = f"{before} {written} {after}"
    start, end = len(before) + 1, len(before) + 1 + len(written)
    found = find_in_text(text, PERSON)
    assert any(m.start < end and start < m.end for m in found)


@given(st.one_of(random_case(EMAIL), zero_width_email(), phone()))
def test_the_span_covers_the_whole_mention(written):
    # Checked against the text itself, not against Find's own spans.
    assert erase_text(f"<< {written} >>") in ("<< [EMAIL] >>", "<< [PHONE] >>")


@given(surrounding, mention, surrounding, mention)
def test_nothing_is_found_after_redaction(before, one, between, two):
    assert find_in_text(erase_text(f"{before} {one} {between} {two}"), PERSON) == []


@given(surrounding, mention, surrounding)
def test_redaction_changes_only_the_matched_spans(before, written, after):
    text = f"{before} {written} {after}"
    want, pos = "", 0
    for m in find_in_text(text, PERSON):
        want += text[pos : m.start] + PLACEHOLDER[m.variant.kind]
        pos = m.end
    assert erase_text(text) == want + text[pos:]


@given(st.emails())
def test_someone_elses_email_is_never_matched(other):
    assume(other.casefold() != EMAIL)
    assert not [m for m in find_in_text(f"From {other} today", PERSON) if m.variant.kind == "email"]


@given(st.data())
def test_any_edit_to_a_report_is_detected(tmp_path_factory, data):
    i = data.draw(st.integers(0, len(EXAMPLE_LINES) - 1))
    line = EXAMPLE_LINES[i]
    j = data.draw(st.integers(0, len(line) - 1))
    new = data.draw(st.characters(codec="utf-8"))
    edited = line[:j] + new + line[j + 1 :]
    try:
        assume(json.loads(edited) != json.loads(line))
    except json.JSONDecodeError:
        pass  # broken JSON must be reported too
    path = tmp_path_factory.mktemp("report") / "r.jsonl"
    path.write_text("\n".join([*EXAMPLE_LINES[:i], edited, *EXAMPLE_LINES[i + 1 :]]), "utf-8")
    assert not verify_report(path, EXAMPLE_ROOT).ok
