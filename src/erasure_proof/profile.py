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

from erasure_proof import number_words

Kind = Literal["name", "email", "phone", "iban", "customer_id"]
Strength = Literal["strong", "weak"]

STRENGTH: dict[Kind, Strength] = {
    "name": "weak",
    "email": "strong",
    "phone": "strong",
    "iban": "strong",
    "customer_id": "strong",
}

# Rule of an email with "_" before it: "_george@example.net" is George's address in Markdown
# italics, or somebody else's. Nothing in the text says which, so a person decides.
SIMILAR = "similar"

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


DEFAULT_COUNTRY = "49"  # a number written nationally ("0151 …") is taken to be German

# Country calling codes are prefix-free (ITU E.164): 1 and 7 are the only one-digit codes,
# these are the two-digit ones, and every other code has three digits. So the code of a number
# written internationally can be read off exactly, without a phone-number library.
_CC2 = frozenset(
    [
        "20",
        "27",
        "30",
        "31",
        "32",
        "33",
        "34",
        "36",
        "39",
        "40",
        "41",
        "43",
        "44",
        "45",
        "46",
        "47",
        "48",
        "49",
        "51",
        "52",
        "53",
        "54",
        "55",
        "56",
        "57",
        "58",
        "60",
        "61",
        "62",
        "63",
        "64",
        "65",
        "66",
        "81",
        "82",
        "84",
        "86",
        "90",
        "91",
        "92",
        "93",
        "94",
        "95",
        "98",
    ]
)
# Italy keeps the leading 0 after the country code (+39 06 …: Rome), and so do San Marino
# (+378 0549 …) and Vatican City (+379 06 …), which use the Italian numbering (B6). Elsewhere
# it's a trunk zero, written "(0)" in "+49 (0)151 …", and dropped.
_KEEPS_ZERO = frozenset({"39", "378", "379"})


def split_phone(s: str, default_country: str = DEFAULT_COUNTRY) -> tuple[str, str]:
    """(country code, national number), digits only.

    "+49 151 2215279", "0049 (0)151 2215279", "(0151) 2215279" -> ("49", "1512215279");
    "+44 20 7946 0958" -> ("44", "2079460958").
    """
    stripped = s.strip()
    digits = re.sub(r"\D", "", stripped)
    if stripped.startswith("+"):
        intl = digits
    elif digits.startswith("00"):
        intl = digits[2:]
    else:
        return default_country, digits.removeprefix("0")
    if intl[:1] in ("1", "7"):
        cc = intl[:1]
    elif intl[:2] in _CC2:
        cc = intl[:2]
    else:
        cc = intl[:3]
    nsn = intl[len(cc) :]
    return cc, nsn if cc in _KEEPS_ZERO else nsn.removeprefix("0")


def phone_key(s: str, default_country: str = DEFAULT_COUNTRY) -> str:
    """Digits only: the national number for German numbers, country code + number otherwise.

    "+49 151 2215279", "0049 151 2215279", "0151 2215279", "0151/221-5279" -> "1512215279";
    "+44 20 7946 0958", "0044 20 7946 0958" -> "442079460958".
    German keys are national numbers so suppression entries made before other countries were
    supported still match (018).
    """
    cc, nsn = split_phone(s, default_country)
    return nsn if cc == DEFAULT_COUNTRY else cc + nsn


def iban_key(s: str) -> str:
    return re.sub(r"[\W_]", "", s).upper()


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
        return "weak" if self.rule == SIMILAR else STRENGTH[self.kind]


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
    # Similar addresses (see SIMILAR) that a person said are somebody else's.
    not_emails: list[str] = field(default_factory=list)
    variants: list[Variant] = field(init=False)

    def __post_init__(self) -> None:
        # Reject junk before anything else (attack report, 2026-12-08): an empty or nonsense
        # identifier normalises to an empty or tiny key, and an empty key matches every record.
        # A script building the command from a CRM row with an empty column must fail here,
        # not erase the database. Cleaned values replace the given ones.
        self.first_name = _clean_name(self.first_name, "first_name")
        self.last_name = _clean_name(self.last_name, "last_name")
        self.emails = [_clean_email(e) for e in self.emails]
        self.phones = [_clean_phone(p) for p in self.phones]
        self.ibans = [_clean_iban(i) for i in self.ibans]
        self.customer_ids = [_clean_customer_id(c) for c in self.customer_ids]
        for kind, values in (
            ("emails", self.emails),
            ("phones", self.phones),
            ("ibans", self.ibans),
            ("customer_ids", self.customer_ids),
        ):
            if len(values) > MAX_PER_KIND:
                raise ValueError(f"at most {MAX_PER_KIND} {kind} per request, got {len(values)}")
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
            other = _idn_other_form(email)
            if other:  # FINDINGS E7: müller.de <-> xn--mller-kva.de
                out.append(_variant(other, "email", "idn"))
        for phone in self.phones:
            out += _phone_variants(phone)
        for iban in self.ibans:
            out.append(_variant(iban, "iban", "given"))
            compact = iban_key(iban)
            grouped = " ".join(compact[i : i + 4] for i in range(0, len(compact), 4))
            out.append(_variant(grouped, "iban", "grouped"))
        for cid in self.customer_ids:
            out.append(_variant(cid, "customer_id", "given"))

        for v in [v for v in out if v.kind == "email"]:  # last: a given address wins over this
            out.append(_variant(f"_{v.text}", "email", SIMILAR))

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
    def warnings(self) -> list[str]:
        """Identifiers that were accepted but probably can't match anything (FINDINGS E3).

        022, the user's option C: a phone without an area code ("2215279") is kept, not
        refused, because it may be written that way somewhere. It can never match a number
        written with its area code ("0151 2215279"), so the caller is told. If it matches
        nothing, the run ends in E1's "nothing found" flow.
        """
        return [
            "a phone has no area code: it can't match anything written with one "
            "(0151 2215279, +49 151 2215279)"
            for p in self.phones
            if not _has_area_code(p)
        ]

    @property
    def strong_variants(self) -> list[Variant]:
        return [v for v in self.variants if v.strength == "strong"]

    @property
    def weak_variants(self) -> list[Variant]:
        """The name forms. A similar email is weak too, but no name: it is never matched fuzzily."""
        return [v for v in self.variants if v.kind == "name"]


# ---- input checks -------------------------------------------------------------------------
# Their messages name the field, never its value: they may end up in a log (A17).

MIN_PHONE_DIGITS = 6  # shorter is an extension or junk, and would match inside other numbers
MIN_CUSTOMER_ID = 3  # "P01"; one or two characters would match all over ordinary text
MAX_PER_KIND = 100  # FINDINGS E11: one request, not a mailing list; bounds Find's runtime
INVISIBLE = dict.fromkeys(
    [0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD]
)  # zero-width, BOM, soft hyphen

# FINDINGS T10: Cyrillic and Greek letters drawn the same as a Latin one (from Unicode's
# confusables list, the clear-cut ones only). "frеd@" with a Cyrillic е looks like Fred's email
# and would slip past Find and the re-upload gate. Folded on both sides, real Cyrillic or Greek
# text still matches itself: "Петров" folds the same in the profile and in the document.
CONFUSABLES = {
    **{ord(k): v for k, v in zip("аеорсухіјѕԁԛԝһӏ", "aeopcyxijsdqwhl", strict=True)},
    **{ord(k): v for k, v in zip("АВЕКМНОРСТХУІЈЅ", "ABEKMHOPCTXYIJS", strict=True)},
    **{ord(k): v for k, v in zip("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧορν", "ABEZHIKMNOPTYXopv", strict=True)},
}

# What matching treats as the same character (FINDINGS E4, E5), applied with NFKC (E6:
# fullwidth "ｆｒｅｄ＠" -> "fred@") to both the profile and the text, so they stay comparable.
FOLD = {
    **INVISIBLE,
    **dict.fromkeys(map(ord, "’‘ʼ´`′"), "'"),  # ’ ‘ ʼ ´ ` ′
    **dict.fromkeys(map(ord, "‐‑‒–—−"), "-"),  # ‐ ‑ ‒ – — −
    **CONFUSABLES,
}


def fold(s: str) -> str:
    """The matching form of a string: apostrophes and dashes unified, invisibles gone, NFKC."""
    return unicodedata.normalize("NFKC", s.translate(FOLD))


def clean(s: str) -> str:
    """The matching form (see `fold`), outer whitespace stripped."""
    return fold(s).strip()


def _clean_name(s: str | None, what: str) -> str | None:
    if s is None:
        return None
    s = " ".join(clean(s).split())
    if not any(ch.isalpha() for ch in s):
        raise ValueError(f"{what} has no letters")
    return s


def _clean_email(s: str) -> str:
    s = clean(s)
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", s):
        raise ValueError("an email is not an email address (name@example.com)")
    return s


def _clean_phone(s: str) -> str:
    s = clean(s)
    if number_words.spans(s):
        s = re.sub(r"[^\d+]", "", number_words.to_digits(s))
    digits = re.sub(r"\D", "", s)
    if len(digits) < MIN_PHONE_DIGITS:
        raise ValueError(f"a phone has fewer than {MIN_PHONE_DIGITS} digits")
    return s


def _has_area_code(phone: str) -> bool:
    return phone.startswith("+") or re.sub(r"\D", "", phone).startswith("0")


def _clean_iban(s: str) -> str:
    s = number_words.to_digits(clean(s))
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", iban_key(s)):
        raise ValueError("an iban is not an IBAN")
    return s


def _clean_customer_id(s: str) -> str:
    s = clean(s)
    if len(s) < MIN_CUSTOMER_ID or not any(ch.isalnum() for ch in s):
        raise ValueError(f"a customer_id is too short (at least {MIN_CUSTOMER_ID} characters)")
    return s


# ---- helpers ------------------------------------------------------------------------------


def _variant(text: str, kind: Kind, rule: str) -> Variant:
    return Variant(text=text, kind=kind, rule=rule, key=KEY_FUNCS[kind](text))


def _idn_other_form(email: str) -> str | None:
    """The same address with its domain in the other IDN form, or None if there is none.

    "j@müller.de" -> "j@xn--mller-kva.de", and back. Mail systems store either one.
    """
    local, _, domain = email.rpartition("@")
    try:
        if not domain.isascii():
            other = domain.encode("idna").decode("ascii")
        elif "xn--" in domain.casefold():
            other = domain.encode("ascii").decode("idna")
        else:
            return None
    except UnicodeError:
        return None
    return f"{local}@{other}" if other != domain else None


def _initials(first: str) -> str:
    """ "Fred" -> "F."; "Anna-Lena" -> "A.-L."; "Hans Peter" -> "H. P." """
    parts = re.split(r"([-\s]+)", first.strip())
    return "".join(p if re.fullmatch(r"[-\s]+", p) else f"{p[0]}." for p in parts if p)


def _phone_variants(phone: str) -> list[Variant]:
    """The given form plus the common international and national spellings.

    We can't know where the area code ends from digits alone, so only the given grouping is
    kept with spaces. Find compares phones by key (digits), so spacing in documents still matches.
    The country comes from the number itself (+44 …); a national number is taken as German.
    Only a German number gets national ("0…") variants: in a German company's documents, a
    national number means a German one.
    """
    country_code, nsn = split_phone(phone)
    out = [_variant(phone, "phone", "given")]
    out.append(_variant(f"+{country_code}{nsn}", "phone", "international_compact"))
    if country_code != DEFAULT_COUNTRY:
        return out
    out.append(_variant(f"0{nsn}", "phone", "national_compact"))

    # Re-use the caller's grouping for the other prefix: "+49 151 2215279" <-> "0151 2215279".
    stripped = phone.strip()
    if stripped.startswith(f"+{country_code} "):
        rest = stripped[len(country_code) + 2 :]
        out.append(_variant(f"0{rest}", "phone", "national"))
    elif stripped.startswith("0") and not re.match(r"0\W*0", stripped) and " " in stripped:
        out.append(_variant(f"+{country_code} {stripped[1:]}", "phone", "international"))
    return out
