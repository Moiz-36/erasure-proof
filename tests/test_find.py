from dataclasses import dataclass, field

from benchmark.find_eval import evaluate_find, request_profile
from erasure_proof.find import find
from erasure_proof.find.content import find_in_text
from erasure_proof.profile import Profile
from erasure_proof.records import Chunk


@dataclass
class ListStore:
    """A store that's just a list, for testing Find without Qdrant."""

    chunks: list[Chunk] = field(default_factory=list)
    location: str = "list:test"

    def iter_chunks(self):
        yield from self.chunks

    def delete_chunks(self, chunk_ids):
        self.chunks = [c for c in self.chunks if c.chunk_id not in set(chunk_ids)]


FRED = Profile(
    first_name="Fred",
    last_name="Hernandez",
    emails=["fred.hernandez@example.net"],
    phones=["+49 151 2215279"],
    ibans=["DE67356230123836077767"],
    customer_ids=["P01"],
)


def chunk(text: str, owner: str | None = "E01", cid: str = "d#0") -> Chunk:
    return Chunk(chunk_id=cid, doc_id=cid.split("#")[0], owner_id=owner, text=text)


# ---- content matching ----


def test_finds_spelling_variants_with_spans():
    text = "Call from F.Hernandez (FRED.HERNANDEZ@EXAMPLE.NET), tel. 0151/221 5279."
    matches = find_in_text(text, FRED)
    assert [m.variant.kind for m in matches] == ["name", "email", "phone"]
    for m in matches:
        assert text[m.start : m.end] == m.text


def test_grouped_iban_is_found():
    assert (
        find_in_text("IBAN DE67 3562 3012 3836 0777 67 hinterlegt.", FRED)[0].variant.kind == "iban"
    )


def test_overlapping_variants_reported_once():
    matches = find_in_text("Mr. Hernandez called.", FRED)
    assert len(matches) == 1 and matches[0].text == "Mr. Hernandez"


def test_no_match_inside_longer_words_or_other_emails():
    assert find_in_text("Fred Hernandezson; xfred.hernandez@example.net.au", FRED) == []
    assert find_in_text("Hernandez joined the call.", FRED) == []  # surname alone


def test_phone_not_matched_inside_longer_number():
    assert find_in_text("Ref 1015122152790", FRED) == []


# ---- confidence ----


def test_owner_tag_is_high():
    hits = find(FRED, [ListStore([chunk("Ticket text without a name.", owner="P01")])])
    assert [(h.source, h.confidence) for h in hits] == [("metadata", "high")]


def test_name_with_strong_identifier_is_high():
    hits = find(FRED, [ListStore([chunk("Fred Hernandez <fred.hernandez@example.net>")])])
    assert {h.confidence for h in hits} == {"high"}


def test_name_alone_goes_to_review():
    hits = find(FRED, [ListStore([chunk("Discussed pricing with F. Hernandez.")])])
    assert [h.confidence for h in hits] == ["review"]


def test_namesake_with_other_contacts_goes_to_review():
    namesake = chunk("CRM note: Fred Hernandez\nContact: fred.hernandez@example.org", owner="X01")
    assert [h.confidence for h in find(FRED, [ListStore([namesake])])] == ["review"]


# ---- against the ground truth ----


def test_find_on_dataset_never_flags_someone_else_high(store, dataset):
    result = evaluate_find([store], dataset)
    assert result.fp_high == 0
    found, total = result.recall_by_form()["standard"]
    assert found == total  # every standard-form appearance is flagged (hard forms may be missed)
    decoy_docs = {a.doc_id for a in dataset.appearances if a.role == "decoy"}
    assert decoy_docs <= {d for p in result.people for d in p.fp_review}


def test_request_profile_uses_only_raw_identifiers(dataset):
    p = dataset.planted[0]
    prof = request_profile(p)
    assert prof.emails == [p.email] and prof.customer_ids == [p.person_id]


def test_name_not_matched_inside_an_email_address():
    assert find_in_text("Contact: fred.hernandez@example.org", FRED) == []


# ---- fuzzy names (DECISIONS.md 011) ----


def test_swapped_letters_in_surname_found_as_fuzzy():
    prof = Profile(first_name="Mark", last_name="Watson")
    [m] = find_in_text("Spoke to Mark Wtason today.", prof)
    assert (m.text, m.variant.rule) == ("Mark Wtason", "given+fuzzy")


def test_fuzzy_umlaut_surname():
    prof = Profile(first_name="Kata", last_name="Klingelhöfer")
    assert [m.text for m in find_in_text("Kata Klineglhöfer rief an", prof)] == [
        "Kata Klineglhöfer"
    ]


def test_fuzzy_rejects_a_different_name():
    prof = Profile(first_name="Mark", last_name="Watson")
    assert find_in_text("Mark Wilson called.", prof) == []  # 3 edits away
    assert find_in_text("Mork Wtason called.", prof) == []  # two words off


def test_fuzzy_needs_two_words_and_a_long_enough_word():
    prof = Profile(first_name="Jo", last_name="Lee")
    assert find_in_text("Jo Lea called.", prof) == []  # "Lee" is too short to fuzz
    prof = Profile(first_name="Mark", last_name="Watson")
    assert find_in_text("Wtason called.", prof) == []  # surname alone stays out (008)


def test_fuzzy_not_inside_an_email():
    prof = Profile(first_name="Mark", last_name="Watson")
    assert find_in_text("write to mark.wtason@example.net", prof) == []


def test_fuzzy_name_alone_goes_to_review():
    prof = Profile(first_name="Mark", last_name="Watson", emails=["mark@example.net"])
    hits = find(prof, [ListStore([chunk("Mark Wtason asked about pricing.")])])
    assert [h.confidence for h in hits] == ["review"]
