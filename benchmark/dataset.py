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
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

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
    """Ground truth: this person appears in this document, written exactly as `surfaces`."""

    doc_id: str
    person_id: str
    role: str  # owner | mention | near_duplicate | decoy
    surfaces: list[str]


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
        # (doc_type, lang, owner_id, text, [(person, role)])
        self._drafts: list[tuple[str, str, str, str, list[tuple[Person, str]]]] = []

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

    def _owned(self, p: Person, doc_type: str, staff: list[Person], role: str) -> str:
        ctx = self._context(p.lang, staff) | self._person_fields(p)
        text = OWNED[(doc_type, p.lang)].format(**ctx)
        self._drafts.append((doc_type, p.lang, p.person_id, text, [(p, role)]))
        return text

    def _mention(self, p: Person, doc_type: str, staff: list[Person]) -> None:
        # Mentions cross languages: a German customer can turn up in English meeting notes.
        lang = self.rng.choice(LANGS)
        ctx = self._context(lang, staff)
        ctx["ref"] = self.rng.choice([p.full, p.initial, p.salutation(lang)])
        ctx["ref_email"] = self.rng.choice([p.email, p.email.upper()])
        text = MENTION[(doc_type, lang)].format(**ctx)
        self._drafts.append((doc_type, lang, ctx["staff_id"], text, [(p, "mention")]))

    def _forward(self, p: Person, original: str, staff: list[Person]) -> None:
        ctx = self._context(p.lang, staff)
        text = FORWARD[p.lang].format(staff=ctx["staff"], original=original)
        self._drafts.append(("forward", p.lang, ctx["staff_id"], text, [(p, "near_duplicate")]))

    def _filler(self, staff: list[Person]) -> None:
        lang = self.rng.choice(LANGS)
        ctx = self._context(lang, staff)
        text = self.rng.choice(FILLER[lang]).format(**ctx)
        self._drafts.append(("note", lang, ctx["staff_id"], text, []))

    # ---- assembly ---------------------------------------------------------------------------

    def generate(self, n_people: int = 5, n_docs: int = 50, n_staff: int = 8) -> Dataset:
        planted = [
            self._new_person(f"P{i + 1:02d}", self.rng.choice(LANGS)) for i in range(n_people)
        ]
        staff = [
            self._new_person(f"E{i + 1:02d}", self.rng.choice(LANGS), domain="corp.example.com")
            for i in range(n_staff)
        ]
        decoy = self._new_person("X01", planted[0].lang, twin_of=planted[0])

        for p in planted:
            ticket = self._owned(p, "ticket", staff, "owner")
            self._owned(p, "crm", staff, "owner")
            self._owned(p, "hr", staff, "owner")
            for doc_type in ("meeting", "email", "ticket_comment"):
                self._mention(p, doc_type, staff)
            self._forward(p, ticket, staff)
        self._owned(decoy, "crm", staff, "decoy")

        if len(self._drafts) > n_docs:
            raise ValueError(f"n_docs={n_docs} is too small for {n_people} people")
        while len(self._drafts) < n_docs:
            self._filler(staff)

        self.rng.shuffle(self._drafts)
        documents, appearances = [], []
        for i, (doc_type, lang, owner_id, text, people) in enumerate(self._drafts, 1):
            doc_id = f"doc-{i:04d}"
            documents.append(Document(doc_id, doc_type, lang, owner_id, text))
            for person, role in people:
                surfaces = list(dict.fromkeys(s for s in person.identifiers() if s in text))
                if not surfaces:
                    raise AssertionError(f"{person.person_id} planted in {doc_id} but not findable")
                appearances.append(Appearance(doc_id, person.person_id, role, surfaces))

        return Dataset([*planted, decoy], staff, documents, appearances)
