"""Generate a fake company's documents with planted people and exact ground truth.

Each planted person appears in four ways:
  owner         records whose metadata names them (support ticket, CRM note, HR record)
  mention       other staff's documents that mention them, often under a variant
                ("A. Schmidt", "Frau Schmidt", an upper-cased email)
  near_duplicate  a forwarded copy of their ticket, owned by the staff member who forwarded it
Plus one decoy: a different person with the same full name as planted person P01. Deleting the
decoy's records is a precision failure, not a success.

Documents are built from templates rather than written by an LLM, so the ground truth is exact
by construction. See DECISIONS.md 003.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Protocol

from faker import Faker

DOMAINS = ["example.com", "example.org", "example.net"]
LANGS = ("en", "de")

ISSUES = {
    "en": [
        "cannot log in after the password reset",
        "was charged twice for the March invoice",
        "does not receive the confirmation emails",
        "wants to export all project data",
        "sees an error when uploading PDFs",
    ],
    "de": [
        "kann sich nach dem Passwort-Reset nicht anmelden",
        "wurde für die Märzrechnung doppelt belastet",
        "erhält keine Bestätigungs-E-Mails",
        "möchte alle Projektdaten exportieren",
        "bekommt beim PDF-Upload eine Fehlermeldung",
    ],
}
TOPICS = {
    "en": [
        "the contract renewal",
        "the pricing change",
        "the data export",
        "the onboarding workshop",
    ],
    "de": [
        "die Vertragsverlängerung",
        "die Preisänderung",
        "den Datenexport",
        "den Onboarding-Workshop",
    ],
}
MEETINGS = {
    "en": ["Account review", "Customer escalations", "Weekly sales sync"],
    "de": ["Kundenreview", "Kundeneskalationen", "Wöchentlicher Vertriebsabgleich"],
}
STATUSES = {
    "en": ["active", "paused", "in arrears"],
    "de": ["aktiv", "pausiert", "im Zahlungsverzug"],
}
HR_NOTES = {
    "en": [
        "Requested parental leave from June.",
        "Salary review scheduled for Q3.",
        "Completed onboarding; laptop issued.",
        "Moved to part-time (30h) on own request.",
    ],
    "de": [
        "Elternzeit ab Juni beantragt.",
        "Gehaltsgespräch für Q3 geplant.",
        "Onboarding abgeschlossen, Laptop ausgegeben.",
        "Auf eigenen Wunsch in Teilzeit (30 Std.) gewechselt.",
    ],
}

OWNED = {
    ("ticket", "en"): (
        "Support ticket #{ticket}\nCustomer: {full} <{email}>\nPhone: {phone}\n\n"
        "The customer {issue}. {staff} asked for a screenshot and escalated the ticket "
        "to second-level support."
    ),
    ("ticket", "de"): (
        "Support-Ticket #{ticket}\nKunde/Kundin: {full} <{email}>\nTelefon: {phone}\n\n"
        "Die Person {issue}. {staff} hat um einen Screenshot gebeten und das Ticket an den "
        "Second-Level-Support eskaliert."
    ),
    ("crm", "en"): (
        "CRM note: {full}\nContact: {email}, {phone}\n"
        "Account status: {status}. Pays by direct debit from IBAN {iban}.\n"
        "Last call with {staff} on {date} about {topic}."
    ),
    ("crm", "de"): (
        "CRM-Notiz: {full}\nKontakt: {email}, {phone}\n"
        "Kontostatus: {status}. Zahlt per Lastschrift von IBAN {iban}.\n"
        "Letztes Gespräch mit {staff} am {date} über {topic}."
    ),
    ("hr", "en"): (
        "HR record\nEmployee: {full}\nPrivate email: {email}\n"
        "Salary account (IBAN): {iban}\nNote: {hr_note}"
    ),
    ("hr", "de"): (
        "Personalakte\nMitarbeiter/in: {full}\nPrivate E-Mail: {email}\n"
        "Gehaltskonto (IBAN): {iban}\nNotiz: {hr_note}"
    ),
}

MENTION = {
    ("meeting", "en"): (
        "Meeting notes: {meeting} ({date})\nAttendees: {staff}, {staff2}\n"
        "- Discussed {topic} with {ref}; they want an answer by Friday.\n"
        "- Budget for Q{q} approved.\n- {staff2} owns the follow-up."
    ),
    ("meeting", "de"): (
        "Besprechungsnotiz: {meeting} ({date})\nTeilnehmende: {staff}, {staff2}\n"
        "- {topic_cap} mit {ref} besprochen; Antwort bis Freitag gewünscht.\n"
        "- Budget für Q{q} freigegeben.\n- {staff2} übernimmt die Nachverfolgung."
    ),
    ("email", "en"): (
        "From: {staff_email}\nTo: support-team@example.com\nSubject: Escalation\n\n"
        "Hi all, {ref} called again because the customer {issue}. Please treat this as priority.\n"
        "Thanks, {staff}"
    ),
    ("email", "de"): (
        "Von: {staff_email}\nAn: support-team@example.com\nBetreff: Eskalation\n\n"
        "Hallo zusammen, {ref} hat erneut angerufen. Problem: Die Person {issue}. "
        "Bitte mit Priorität behandeln.\nDanke, {staff}"
    ),
    ("ticket_comment", "en"): (
        "Internal comment on ticket #{ticket}\nDuplicate account found for {ref_email}. "
        "Merged into the main account by {staff}. No customer action needed."
    ),
    ("ticket_comment", "de"): (
        "Interner Kommentar zu Ticket #{ticket}\nDoppeltes Konto für {ref_email} gefunden. "
        "Von {staff} mit dem Hauptkonto zusammengeführt. Keine Aktion der Kundin/des Kunden nötig."
    ),
}

FORWARD = {
    "en": "Forwarded by {staff}:\n\n{original}",
    "de": "Weitergeleitet von {staff}:\n\n{original}",
}

FILLER = {
    "en": [
        (
            "Meeting notes: {meeting} ({date})\nAttendees: {staff}, {staff2}\n"
            "- Reviewed open tickets; the backlog is down to {n}.\n- {staff} will update the FAQ."
        ),
        (
            "Release note {version}\n- Faster PDF upload.\n"
            "- Fixed a bug that delayed confirmation emails.\nOwner: {staff}"
        ),
    ],
    "de": [
        (
            "Besprechungsnotiz: {meeting} ({date})\nTeilnehmende: {staff}, {staff2}\n"
            "- Offene Tickets geprüft; der Rückstand liegt bei {n}.\n- {staff} aktualisiert die FAQ."
        ),
        (
            "Release-Notiz {version}\n- Schnellerer PDF-Upload.\n"
            "- Fehler behoben, durch den Bestätigungs-E-Mails verzögert wurden.\n"
            "Verantwortlich: {staff}"
        ),
    ],
}


def ascii_fold(s: str) -> str:
    """Fold German umlauts the way email addresses spell them (ü -> ue), then drop accents."""
    for src, dst in (
        ("ä", "ae"),
        ("ö", "oe"),
        ("ü", "ue"),
        ("Ä", "Ae"),
        ("Ö", "Oe"),
        ("Ü", "Ue"),
        ("ß", "ss"),
    ):
        s = s.replace(src, dst)
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


@dataclass(frozen=True)
class Person:
    person_id: str
    first: str
    last: str
    gender: str  # "f" or "m", only used for salutations
    lang: str
    email: str
    phone: str  # international format, "+49 151 1234567"
    iban: str
    is_decoy: bool = False

    @property
    def full(self) -> str:
        return f"{self.first} {self.last}"

    @property
    def initial(self) -> str:
        return f"{self.first[0]}. {self.last}"

    @property
    def phone_national(self) -> str:
        return "0" + self.phone.removeprefix("+49 ")

    def salutation(self, lang: str) -> str:
        if lang == "de":
            return f"{'Frau' if self.gender == 'f' else 'Herr'} {self.last}"
        return f"{'Ms.' if self.gender == 'f' else 'Mr.'} {self.last}"

    def identifiers(self) -> list[str]:
        """Every surface form this generator can write for the person."""
        return [
            self.full,
            self.initial,
            self.salutation("en"),
            self.salutation("de"),
            self.email,
            self.email.upper(),
            self.phone,
            self.phone_national,
            self.iban,
        ]

    def unique_identifiers(self) -> list[str]:
        """Identifiers no other person shares (names can collide; contact details must not)."""
        return [self.email, self.email.upper(), self.phone, self.phone_national, self.iban]


@dataclass(frozen=True)
class Document:
    doc_id: str
    doc_type: str
    lang: str
    owner_id: str
    text: str


@dataclass(frozen=True)
class Appearance:
    """Ground truth: this person appears in this document, written exactly as `surfaces`.

    `form` says how a mention refers to the person, so Find recall can be broken down by it:
      standard      full name, initial ("A. Schmidt") or salutation ("Frau Schmidt"), or an email
      reversed      "Schmidt, Anna"
      lowercase     "anna schmidt"
      nickname      "Kathi Schmidt" for Katharina
      typo          "Anna Schmitd"
      surname_only  "Schmidt"
    Owner, near-duplicate and decoy appearances are always "standard".
    """

    doc_id: str
    person_id: str
    role: str  # owner | mention | near_duplicate | decoy
    surfaces: list[str]
    form: str = "standard"


@dataclass
class Dataset:
    people: list[Person]  # planted people and decoys
    staff: list[Person]
    documents: list[Document]
    appearances: list[Appearance]

    @property
    def planted(self) -> list[Person]:
        return [p for p in self.people if not p.is_decoy]

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        _write_jsonl(out / "documents.jsonl", [asdict(d) for d in self.documents])
        _write_jsonl(out / "ground_truth.jsonl", [asdict(a) for a in self.appearances])
        (out / "people.json").write_text(
            json.dumps(
                {
                    "people": [asdict(p) for p in self.people],
                    "staff": [asdict(s) for s in self.staff],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, out: Path) -> Dataset:
        people = json.loads((out / "people.json").read_text(encoding="utf-8"))
        return cls(
            people=[Person(**p) for p in people["people"]],
            staff=[Person(**s) for s in people["staff"]],
            documents=[Document(**d) for d in _read_jsonl(out / "documents.jsonl")],
            appearances=[Appearance(**a) for a in _read_jsonl(out / "ground_truth.jsonl")],
        )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


NICKNAMES = {
    "Alexander": "Alex",
    "Christopher": "Chris",
    "Daniel": "Dan",
    "Elizabeth": "Liz",
    "Jennifer": "Jen",
    "Johannes": "Hannes",
    "Katharina": "Kathi",
    "Matthew": "Matt",
    "Michael": "Mike",
    "Nicholas": "Nick",
    "Robert": "Bob",
    "Thomas": "Tom",
    "William": "Bill",
    "Joseph": "Joe",
    "Richard": "Rick",
    "James": "Jim",
    "Margaret": "Maggie",
    "Andreas": "Andi",
    "Wolfgang": "Wolf",
    "Susanne": "Susi",
    "Stefanie": "Steffi",
    "Christian": "Chris",
    "Benjamin": "Ben",
    "Samantha": "Sam",
    "Rebecca": "Becky",
    "Patricia": "Patty",
    "Anthony": "Tony",
    "Jessica": "Jess",
    "Kimberly": "Kim",
    "Amanda": "Mandy",
}

# Share of mentions written in a hard form, which Find's rules may or may not catch.
HARD_FORM_RATE = 0.3
HARD_FORMS = ("reversed", "lowercase", "nickname", "typo", "surname_only")


def typo(word: str, rng: random.Random) -> str:
    """Swap two neighbouring letters inside the word: "Schmidt" -> "Schmdit"."""
    candidates = [i for i in range(1, len(word) - 2) if word[i] != word[i + 1]]
    if not candidates:
        return word + word[-1]
    i = rng.choice(candidates)
    return word[:i] + word[i + 1] + word[i] + word[i + 2 :]


@dataclass
class Draft:
    """A document before it gets its doc_id. `people` is [(person, role, form, extra_surfaces)].

    extra_surfaces are forms the generator wrote that Person.identifiers() doesn't know about
    (a typo, a nickname), so the ground truth must be told about them explicitly.
    """

    doc_type: str
    lang: str
    owner_id: str
    text: str
    people: list[tuple[Person, str, str, list[str]]]
    forward_of: Draft | None = None  # a forward is rebuilt from the (paraphrased) original


class Paraphraser(Protocol):
    def paraphrase(self, masked_text: str, lang: str) -> str | None:
        """Rewrite a document whose identifiers are replaced by ⟦n⟧ tokens. None = gave up."""
        ...


class Generator:
    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.fakers = {"en": Faker("en_US"), "de": Faker("de_DE")}
        for i, fk in enumerate(self.fakers.values()):
            fk.seed_instance(seed + i)
        self._last_names: set[str] = set()
        self._emails: set[str] = set()
        self._phones: set[str] = set()
        self._ticket = self.rng.randint(4000, 5000)
        self._drafts: list[Draft] = []
        self.paraphrase_stats = {"paraphrased": 0, "kept_template": 0}

    # ---- people -----------------------------------------------------------------------------

    def _new_person(
        self,
        person_id: str,
        lang: str,
        *,
        twin_of: Person | None = None,
        domain: str | None = None,
    ) -> Person:
        if twin_of is not None:
            first, last, gender = twin_of.first, twin_of.last, twin_of.gender
        else:
            fk = self.fakers[lang]
            gender = self.rng.choice("fm")
            while True:
                first = fk.first_name_female() if gender == "f" else fk.first_name_male()
                last = fk.last_name()
                # Unique, single-word surnames keep "Herr Schmidt" unambiguous in the ground truth.
                if last not in self._last_names and " " not in last and "-" not in last:
                    break
            self._last_names.add(last)

        local = f"{ascii_fold(first)}.{ascii_fold(last)}".lower().replace(" ", "")
        email = f"{local}@{domain or self.rng.choice(DOMAINS)}"
        while email in self._emails:
            email = f"{local}{self.rng.randint(2, 99)}@{domain or self.rng.choice(DOMAINS)}"
        self._emails.add(email)

        phone = f"+49 15{self.rng.randint(1, 9)} {self.rng.randint(1_000_000, 9_999_999)}"
        while phone in self._phones:
            phone = f"+49 15{self.rng.randint(1, 9)} {self.rng.randint(1_000_000, 9_999_999)}"
        self._phones.add(phone)

        return Person(
            person_id=person_id,
            first=first,
            last=last,
            gender=gender,
            lang=lang,
            email=email,
            phone=phone,
            iban=self.fakers["de"].iban(),
            is_decoy=twin_of is not None,
        )

    # ---- documents --------------------------------------------------------------------------

    def _context(self, lang: str, staff: list[Person]) -> dict[str, str]:
        s1, s2 = self.rng.sample(staff, 2)
        self._ticket += self.rng.randint(1, 40)
        topic = self.rng.choice(TOPICS[lang])
        return {
            "staff": s1.full,
            "staff2": s2.full,
            "staff_email": s1.email,
            "staff_id": s1.person_id,
            "ticket": str(self._ticket),
            "issue": self.rng.choice(ISSUES[lang]),
            "topic": topic,
            "topic_cap": topic[0].upper() + topic[1:],
            "meeting": self.rng.choice(MEETINGS[lang]),
            "status": self.rng.choice(STATUSES[lang]),
            "hr_note": self.rng.choice(HR_NOTES[lang]),
            "date": (date(2026, 1, 5) + timedelta(days=self.rng.randint(0, 300))).isoformat(),
            "q": str(self.rng.randint(1, 4)),
            "n": str(self.rng.randint(5, 60)),
            "version": f"2.{self.rng.randint(0, 9)}.{self.rng.randint(0, 9)}",
        }

    @staticmethod
    def _person_fields(p: Person) -> dict[str, str]:
        return {"full": p.full, "email": p.email, "phone": p.phone, "iban": p.iban}

    def _owned(self, p: Person, doc_type: str, staff: list[Person], role: str) -> Draft:
        ctx = self._context(p.lang, staff) | self._person_fields(p)
        text = OWNED[(doc_type, p.lang)].format(**ctx)
        draft = Draft(doc_type, p.lang, p.person_id, text, [(p, role, "standard", [])])
        self._drafts.append(draft)
        return draft

    def _name_ref(self, p: Person, lang: str) -> tuple[str, str]:
        """How a mention refers to the person by name: (text, form)."""
        if self.rng.random() >= HARD_FORM_RATE:
            return self.rng.choice([p.full, p.initial, p.salutation(lang)]), "standard"
        form = self.rng.choice(HARD_FORMS)
        if form == "nickname" and p.first not in NICKNAMES:
            form = "typo"
        match form:
            case "reversed":
                return f"{p.last}, {p.first}", form
            case "lowercase":
                return p.full.lower(), form
            case "nickname":
                return f"{NICKNAMES[p.first]} {p.last}", form
            case "typo":
                return f"{p.first} {typo(p.last, self.rng)}", form
            case _:
                return p.last, "surname_only"

    def _mention(self, p: Person, doc_type: str, staff: list[Person]) -> None:
        # Mentions cross languages: a German customer can turn up in English meeting notes.
        lang = self.rng.choice(LANGS)
        ctx = self._context(lang, staff)
        ctx["ref"], form = self._name_ref(p, lang)
        ctx["ref_email"] = self.rng.choice([p.email, p.email.upper()])
        if doc_type == "ticket_comment":
            form, extra = "standard", []  # this template refers by email only
        else:
            extra = [ctx["ref"]]
        text = MENTION[(doc_type, lang)].format(**ctx)
        self._drafts.append(
            Draft(doc_type, lang, ctx["staff_id"], text, [(p, "mention", form, extra)])
        )

    def _forward(self, p: Person, original: Draft, staff: list[Person]) -> None:
        ctx = self._context(p.lang, staff)
        text = FORWARD[p.lang].format(staff=ctx["staff"], original=original.text)
        self._drafts.append(
            Draft(
                "forward",
                p.lang,
                ctx["staff_id"],
                text,
                [(p, "near_duplicate", "standard", [])],
                forward_of=original,
            )
        )

    def _filler(self, staff: list[Person]) -> None:
        lang = self.rng.choice(LANGS)
        ctx = self._context(lang, staff)
        text = self.rng.choice(FILLER[lang]).format(**ctx)
        self._drafts.append(Draft("note", lang, ctx["staff_id"], text, []))

    # ---- paraphrasing -----------------------------------------------------------------------

    def _paraphrase_all(
        self, paraphraser: Paraphraser, everyone: list[Person], include_fillers: bool
    ) -> None:
        """Rewrite drafts with an LLM while keeping every identifier byte-for-byte.

        Each identifier in the text is swapped for a token (⟦0⟧, ⟦1⟧, ...) before the model sees
        it and swapped back afterwards. The model only ever rewrites the prose around the
        people, so the ground truth stays exact (DECISIONS.md 003, 010). A rewrite that drops a
        token, invents one or comes back empty is thrown away and the template text is kept.
        """
        known = {s for p in everyone for s in p.identifiers()}
        todo = [d for d in self._drafts if d.forward_of is None and (d.people or include_fillers)]
        for n, d in enumerate(todo, 1):
            protect = known | {s for _, _, _, extra in d.people for s in extra}
            masked, mapping = mask(d.text, protect)
            out = paraphraser.paraphrase(masked, d.lang)
            restored = unmask(out, mapping) if out is not None else None
            if restored is None:
                self.paraphrase_stats["kept_template"] += 1
            else:
                d.text = restored
                self.paraphrase_stats["paraphrased"] += 1
            if n % 25 == 0 or n == len(todo):
                print(f"  paraphrased {n}/{len(todo)}", flush=True)

        # Forwards copy their (now paraphrased) original, so they stay true near-duplicates.
        for d in self._drafts:
            if d.forward_of is not None:
                staff_line = d.text.split("\n", 1)[0]
                d.text = f"{staff_line}\n\n{d.forward_of.text}"

    # ---- assembly ---------------------------------------------------------------------------

    def generate(
        self,
        n_people: int = 5,
        n_docs: int = 50,
        n_staff: int = 8,
        n_decoys: int = 1,
        paraphraser: Paraphraser | None = None,
        paraphrase_fillers: bool = False,
    ) -> Dataset:
        planted = [
            self._new_person(f"P{i + 1:02d}", self.rng.choice(LANGS)) for i in range(n_people)
        ]
        staff = [
            self._new_person(f"E{i + 1:02d}", self.rng.choice(LANGS), domain="corp.example.com")
            for i in range(n_staff)
        ]
        # Decoys are namesakes of the first planted people: same name, nothing else shared.
        decoys = [
            self._new_person(f"X{i + 1:02d}", planted[i].lang, twin_of=planted[i])
            for i in range(min(n_decoys, n_people))
        ]

        for p in planted:
            ticket = self._owned(p, "ticket", staff, "owner")
            self._owned(p, "crm", staff, "owner")
            self._owned(p, "hr", staff, "owner")
            for doc_type in ("meeting", "email", "ticket_comment"):
                self._mention(p, doc_type, staff)
            self._forward(p, ticket, staff)
        for decoy in decoys:
            self._owned(decoy, "crm", staff, "decoy")

        if len(self._drafts) > n_docs:
            raise ValueError(f"n_docs={n_docs} is too small for {n_people} people")
        while len(self._drafts) < n_docs:
            self._filler(staff)

        everyone = [*planted, *decoys, *staff]
        if paraphraser is not None:
            self._paraphrase_all(paraphraser, everyone, paraphrase_fillers)

        self.rng.shuffle(self._drafts)
        documents, appearances = [], []
        for i, d in enumerate(self._drafts, 1):
            doc_id = f"doc-{i:04d}"
            documents.append(Document(doc_id, d.doc_type, d.lang, d.owner_id, d.text))
            for person, role, form, extra in d.people:
                candidates = [*person.identifiers(), *extra]
                surfaces = list(dict.fromkeys(s for s in candidates if s in d.text))
                if not surfaces:
                    raise AssertionError(f"{person.person_id} planted in {doc_id} but not findable")
                appearances.append(Appearance(doc_id, person.person_id, role, surfaces, form))

        return Dataset([*planted, *decoys], staff, documents, appearances)


# ---- masking for the paraphraser --------------------------------------------------------------

_TOKEN = re.compile(r"⟦(\d+)⟧")


def mask(text: str, protect: set[str]) -> tuple[str, dict[str, str]]:
    """Replace every protected string in `text` with a token. Longest first, so "Herr Schmidt"
    becomes one token instead of "Herr ⟦3⟧"."""
    mapping: dict[str, str] = {}
    for s in sorted((s for s in protect if s and s in text), key=len, reverse=True):
        if s not in text:  # already swallowed by a longer string
            continue
        token = f"⟦{len(mapping)}⟧"
        mapping[token] = s
        text = text.replace(s, token)
    return text, mapping


def unmask(text: str, mapping: dict[str, str]) -> str | None:
    """Put the identifiers back. None if the model dropped a token or made one up."""
    text = text.strip()
    if not text:
        return None
    used = {f"⟦{m.group(1)}⟧" for m in _TOKEN.finditer(text)}
    if used != set(mapping):
        return None
    return _TOKEN.sub(lambda m: mapping[m.group()], text)
