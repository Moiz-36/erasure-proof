"""Build a profile of one person: the identifiers given, plus the variants they show up as.

A profile is the input to Find. It answers two questions:
  1. Which strings should we search for?        -> `Profile.variants`
  2. Is this string from a document one of them? -> `Profile.match`

Every variant has a *strength*:
  strong  email, phone, IBAN, customer ID. Unique to one person, so one hit is enough.
  weak    name forms. Two people can share a name (the decoy in the benchmark does), so a weak
          hit needs a strong identifier nearby before Find treats it as high confidence.

Matching compares *keys*, not raw text. A key is the identifier normalised for its kind
(email lower-cased, phone reduced to digits, name case- and umlaut-folded), so
"FRED.HERNANDEZ@EXAMPLE.NET" and "fred.hernandez@example.net" are the same email without listing
every spelling as its own variant.

This module only uses what the caller gives it. It never imports the benchmark generator, so
the benchmark can check it against the ground truth honestly (DECISIONS.md 006).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

Kind = Literal["name", "email", "phone", "iban", "customer_id"]
Strength = Literal["strong", "weak"]

STRENGTH: dict[Kind, Strength] = {
    "name": "weak",
    "email": "strong",
    "phone": "strong",
    "iban": "strong",
    "customer_id": "strong",
}

# Salutations in both supported languages. We don't ask for the person's gender (asking an
# erasure requester for more personal data than needed is the wrong direction), so every form is
# generated. They are weak variants, so a wrong-gender form can never cause a delete on its own.
SALUTATIONS = ("Mr.", "Mr", "Ms.", "Ms", "Mrs.", "Mrs", "Herr", "Frau")

_UMLAUTS = (
    ("ä", "ae"),
    ("ö", "oe"),
    ("ü", "ue"),
    ("Ä", "Ae"),
    ("Ö", "Oe"),
    ("Ü", "Ue"),
    ("ß", "ss"),
)


# ---- normalisation ------------------------------------------------------------------------


def fold_umlauts(s: str) -> str:
    """ü -> ue, ß -> ss: how German names are spelled when umlauts aren't available."""
    for src, dst in _UMLAUTS:
        s = s.replace(src, dst)
    return s


def strip_accents(s: str) -> str:
    """ü -> u, é -> e: the other common fallback (what a careless form or keyboard produces)."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def name_key(s: str) -> str:
    """Case-fold, fold umlauts, drop remaining accents, and collapse spaces and dots.

    "Frau  Müller" -> "frau mueller"; "F.Hernandez" and "F. Hernandez" -> "f hernandez".
    """
    s = strip_accents(fold_umlauts(s)).casefold()
    s = re.sub(r"[.,]", " ", s)
    return " ".join(s.split())


def email_key(s: str) -> str:
    return s.strip().casefold()


def phone_key(s: str, country_code: str = "49") -> str:
    """The national number as digits only, without country code or trunk zero.

    "+49 151 2215279", "0049 151 2215279", "0151 2215279", "0151/221-5279" -> "1512215279".
    """
    digits = re.sub(r"\D", "", s)
    if s.strip().startswith("+") and digits.startswith(country_code):
        digits = digits[len(country_code) :]
    elif digits.startswith("00" + country_code):
        digits = digits[2 + len(country_code) :]
    return digits.removeprefix("0")


def iban_key(s: str) -> str:
    return re.sub(r"\s", "", s).upper()


def customer_id_key(s: str) -> str:
    return s.strip().casefold()


KEY_FUNCS = {
    "name": name_key,
    "email": email_key,
    "phone": phone_key,
    "iban": iban_key,
    "customer_id": customer_id_key,
}


# ---- profile ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    """One way the person can be written.

    text      a surface form to search for, e.g. "F. Hernandez"
    kind      which identifier it comes from
    rule      how it was generated ("given", "initial", "salutation", ...), for the report
    key       the normalised form used for matching
    """

    text: str
    kind: Kind
    rule: str
    key: str

    @property
    def strength(self) -> Strength:
        return STRENGTH[self.kind]


@dataclass
class Profile:
    first_name: str | None = None
    last_name: str | None = None
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    ibans: list[str] = field(default_factory=list)
    customer_ids: list[str] = field(default_factory=list)
    # "f" or "m": which salutation the person uses, usually from the CRM record. Optional
    # (DECISIONS.md 008, changed 2026-11-29). It never narrows what Find looks for, every
    # salutation is still matched; it only stops a wrong-gender salutation ("Mrs. Hernandez"
    # in Fred's ticket, likely a relative) from being raised by spreading (019).
    gender: str | None = None
    variants: list[Variant] = field(init=False)

    def __post_init__(self) -> None:
        if not (self.last_name or self.emails or self.phones or self.ibans or self.customer_ids):
            raise ValueError("a profile needs at least one identifier")
        if self.first_name and not self.last_name:
            # A first name alone matches far too many people to be a useful identifier.
            raise ValueError("first_name needs last_name")
        if self.gender not in (None, "f", "m"):
            raise ValueError("gender must be 'f', 'm' or None")
        self.variants = self._build_variants()

    # -- variant generation --

    def _build_variants(self) -> list[Variant]:
        out: list[Variant] = []
        if self.last_name:
            out += self._name_variants()
        for email in self.emails:
            out.append(_variant(email, "email", "given"))
            out.append(_variant(email.casefold(), "email", "lowercase"))
        for phone in self.phones:
            out += _phone_variants(phone)
        for iban in self.ibans:
            out.append(_variant(iban, "iban", "given"))
            compact = iban_key(iban)
            grouped = " ".join(compact[i : i + 4] for i in range(0, len(compact), 4))
            out.append(_variant(grouped, "iban", "grouped"))
        for cid in self.customer_ids:
            out.append(_variant(cid, "customer_id", "given"))

        # Keep one variant per (kind, text); the first rule that produced it wins.
        seen: dict[tuple[str, str], Variant] = {}
        for v in out:
            seen.setdefault((v.kind, v.text), v)
        return list(seen.values())

    def _name_variants(self) -> list[Variant]:
        first, last = self.first_name, self.last_name
        assert last is not None
        forms: list[tuple[str, str]] = []
        if first:
            initials = _initials(first)
            forms += [
                (f"{first} {last}", "given"),
                (f"{last}, {first}", "reversed"),
                (f"{initials} {last}", "initial"),
                (f"{initials.replace('.', '')} {last}", "initial"),
            ]
            if initials != f"{first[0]}.":
                # "Maria-Theresia Renner" is also written "M. Renner", not only "M.-T. Renner".
                # Found by the 2,000-document benchmark, P45.
                forms.append((f"{first[0]}. {last}", "initial_first_only"))
        # Surname alone is deliberately NOT a variant: "Jones" would hit every Jones in the
        # company. A surname only counts together with a salutation or an initial.
        forms += [(f"{s} {last}", "salutation") for s in SALUTATIONS]

        out: list[Variant] = []
        for text, rule in forms:
            out.append(_variant(text, "name", rule))
            # Spelling fallbacks for umlauts: "Müller" -> "Mueller" and "Muller".
            for folded, fold_rule in (
                (fold_umlauts(text), "umlaut_folded"),
                (strip_accents(text), "accent_stripped"),
            ):
                if folded != text:
                    out.append(_variant(folded, "name", f"{rule}+{fold_rule}"))
        return out

    # -- matching --

    def match(self, surface: str) -> Variant | None:
        """Return the variant this string is a spelling of, or None.

        Compares keys, so case, spacing, umlaut spelling and phone formatting don't matter.
        This checks a whole candidate string; finding candidates inside a long text is Find's job.
        """
        for v in self.variants:
            if KEY_FUNCS[v.kind](surface) == v.key:
                return v
        return None

    @property
    def strong_variants(self) -> list[Variant]:
        return [v for v in self.variants if v.strength == "strong"]

    @property
    def weak_variants(self) -> list[Variant]:
        return [v for v in self.variants if v.strength == "weak"]


# ---- helpers ------------------------------------------------------------------------------


def _variant(text: str, kind: Kind, rule: str) -> Variant:
    return Variant(text=text, kind=kind, rule=rule, key=KEY_FUNCS[kind](text))


def _initials(first: str) -> str:
    """ "Fred" -> "F."; "Anna-Lena" -> "A.-L."; "Hans Peter" -> "H. P." """
    parts = re.split(r"([-\s]+)", first.strip())
    return "".join(p if re.fullmatch(r"[-\s]+", p) else f"{p[0]}." for p in parts if p)


def _phone_variants(phone: str, country_code: str = "49") -> list[Variant]:
    """The given form plus the common international and national spellings.

    We can't know where the area code ends from digits alone, so only the given grouping is
    kept with spaces. Find compares phones by key (digits), so spacing in documents still matches.
    """
    nsn = phone_key(phone, country_code)
    out = [_variant(phone, "phone", "given")]
    out.append(_variant(f"+{country_code}{nsn}", "phone", "international_compact"))
    out.append(_variant(f"0{nsn}", "phone", "national_compact"))

    # Re-use the caller's grouping for the other prefix: "+49 151 2215279" <-> "0151 2215279".
    stripped = phone.strip()
    if stripped.startswith(f"+{country_code} "):
        rest = stripped[len(country_code) + 2 :]
        out.append(_variant(f"0{rest}", "phone", "national"))
    elif stripped.startswith("0") and not stripped.startswith("00") and " " in stripped:
        out.append(_variant(f"+{country_code} {stripped[1:]}", "phone", "international"))
    return out
