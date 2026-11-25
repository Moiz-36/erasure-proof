from pathlib import Path

import pytest

from benchmark.dataset import Dataset, Generator
from erasure_proof.profile import Profile, name_key, phone_key


def profile_from_request(p) -> Profile:
    """What an erasure request would hand the tool: raw identifiers, nothing generator-made."""
    return Profile(
        first_name=p.first, last_name=p.last, emails=[p.email], phones=[p.phone], ibans=[p.iban]
    )


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    committed = Path("data/dataset")
    if (committed / "people.json").exists():
        return Dataset.load(committed)
    return Generator(seed=7).generate()


# ---- normalisation ----


def test_name_key_folds_case_umlauts_and_dots():
    assert name_key("Frau  Müller") == name_key("frau mueller")
    assert name_key("F.Hernandez") == name_key("f. hernandez")


@pytest.mark.parametrize(
    "spelling",
    ["+49 151 2215279", "0049 151 2215279", "0151 2215279", "0151/221-5279", "+491512215279"],
)
def test_phone_key_ignores_format(spelling):
    assert phone_key(spelling) == "1512215279"


# ---- variants ----


def test_german_name_variants():
    prof = Profile(first_name="Jürgen", last_name="Müller")
    texts = {v.text for v in prof.variants}
    assert {"Jürgen Müller", "J. Müller", "Herr Müller", "Müller, Jürgen"} <= texts
    assert {"Juergen Mueller", "Jurgen Muller", "Herr Mueller"} <= texts
    assert "Müller" not in texts  # surname alone is too ambiguous


def test_hyphenated_first_name_initials():
    texts = {v.text for v in Profile(first_name="Anna-Lena", last_name="Schmidt").variants}
    assert "A.-L. Schmidt" in texts


def test_strength_names_weak_contacts_strong():
    prof = Profile(first_name="Fred", last_name="Hernandez", emails=["fred@example.net"])
    assert {v.kind for v in prof.weak_variants} == {"name"}
    assert {v.kind for v in prof.strong_variants} == {"email"}


def test_match_is_spelling_insensitive():
    prof = Profile(
        last_name="Hernandez",
        first_name="Fred",
        emails=["Fred.Hernandez@example.net"],
        ibans=["DE67356230123836077767"],
    )
    assert prof.match("FRED.HERNANDEZ@EXAMPLE.NET").kind == "email"
    assert prof.match("DE67 3562 3012 3836 0777 67").kind == "iban"
    assert prof.match("f. hernandez").rule == "initial"
    assert prof.match("Hernandez") is None
    assert prof.match("Fred Miller") is None


def test_profile_needs_an_identifier():
    with pytest.raises(ValueError):
        Profile()
    with pytest.raises(ValueError):
        Profile(first_name="Fred")


# ---- against the benchmark ground truth ----


def test_every_planted_surface_form_is_matched(dataset):
    """Variant recall on the dataset: each surface form in the ground truth matches the profile.

    Checked against ground truth written by the generator, while the profile is built only from
    the raw identifiers an erasure request would contain. Hard forms (typo, surname_only,
    nickname, ...) are excluded on purpose: they are planted to measure Find's misses.
    """
    missed = []
    for person in dataset.planted:
        prof = profile_from_request(person)
        for a in dataset.appearances:
            if a.person_id != person.person_id or a.form != "standard":
                continue
            missed += [(a.doc_id, s) for s in a.surfaces if prof.match(s) is None]
    assert missed == []


def test_decoy_collides_only_on_weak_variants(dataset):
    """The namesake matches P01's name forms but none of P01's strong identifiers."""
    p01 = next(p for p in dataset.planted if p.person_id == "P01")
    decoy = next(p for p in dataset.people if p.is_decoy)
    prof = profile_from_request(p01)
    decoy_surfaces = next(a for a in dataset.appearances if a.person_id == decoy.person_id).surfaces
    hits = [prof.match(s) for s in decoy_surfaces]
    assert any(h and h.strength == "weak" for h in hits)
    assert not any(h and h.strength == "strong" for h in hits)


def test_double_first_name_also_matches_single_initial():
    prof = Profile(first_name="Maria-Theresia", last_name="Renner")
    assert prof.match("M. Renner") is not None
    assert prof.match("M.-T. Renner") is not None
