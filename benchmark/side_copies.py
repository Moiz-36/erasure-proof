"""Side copies: the source files, query log and semantic cache a real RAG system builds up.

Built from the dataset at benchmark time, with the ground truth recorded while each record is
made (as in 003):

  source files    one `<doc_id>.txt` per document. Same people as the documents, so the
                  document ground truth applies unchanged.
  query log       questions staff ask about a person ("Open tickets for anna.schmidt@…"),
                  self-service questions a customer asks about themselves under their own
                  user ID ("Why was I charged twice?"), questions about the decoy namesakes,
                  and filler questions about nobody.
  semantic cache  one entry per logged question: the question, a templated answer, and the
                  chunk IDs retrieved for it. Half the answers about a person name them, half
                  only say "this customer". The answers are templates, not LLM output, so the
                  ground truth stays exact.

Cache ground truth: an entry belongs to a person when
  about    its question refers to them, or
  derived  one of the chunks it was built from is one of their appearances (it may carry
           their data without naming them; dropping a cache entry loses nothing).
The second clause uses the document ground truth, never Find's own hits (006).

What this does NOT model: follow-up questions with no identifier ("and the refund?"), which
only a conversation ID ties to a person, and caches keyed by user. Both are honest gaps.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from benchmark.dataset import TOPICS, Appearance, Dataset, Person, typo
from erasure_proof.embed import Embedder
from erasure_proof.stores.files import SourceFileStore
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.stores.query_log import QueryLogStore
from erasure_proof.stores.semantic_cache import SemanticCache

ABOUT = {
    "en": [
        "What do we know about {ref}?",
        "Open tickets for {ref}",
        "Has {ref} been refunded yet?",
        "Summarise the last conversation with {ref}",
        "Which plan is {ref} on?",
    ],
    "de": [
        "Was wissen wir über {ref}?",
        "Offene Tickets von {ref}",
        "Wurde {ref} schon erstattet?",
        "Fasse das letzte Gespräch mit {ref} zusammen",
        "Welchen Tarif hat {ref}?",
    ],
}
SELF = {
    "en": [
        "Why was I charged twice?",
        "I can't log in after resetting my password",
        "Where is my data export?",
    ],
    "de": [
        "Warum wurde ich doppelt belastet?",
        "Ich kann mich nach dem Passwort-Reset nicht anmelden",
        "Wo ist mein Datenexport?",
    ],
}
FILLER = {
    "en": [
        "How do I reset a password?",
        "What changed in release 2.{n}?",
        "Summarise {topic}",
        "How many tickets were opened in Q{q}?",
    ],
    "de": [
        "Wie setze ich ein Passwort zurück?",
        "Was ist neu in Release 2.{n}?",
        "Fasse {topic} zusammen",
        "Wie viele Tickets gab es in Q{q}?",
    ],
}
ANSWER_NAMED = {
    "en": "{name} has {n} open ticket(s). The latest, #{ticket}, is {status}.",
    "de": "{name} hat {n} offene(s) Ticket(s). Das letzte, #{ticket}, ist {status}.",
}
ANSWER_PRONOUN = {
    "en": "This customer has {n} open ticket(s). The latest, #{ticket}, is {status}.",
    "de": "Diese Person hat {n} offene(s) Ticket(s). Das letzte, #{ticket}, ist {status}.",
}
ANSWER_SELF = {
    "en": "Your ticket #{ticket} is {status}. We will email you when it changes.",
    "de": "Ihr Ticket #{ticket} ist {status}. Wir melden uns per E-Mail, sobald sich etwas ändert.",
}
ANSWER_FILLER = {
    "en": "I found {n} related documents. The short answer: see the support wiki.",
    "de": "Ich habe {n} passende Dokumente gefunden. Kurz: siehe Support-Wiki.",
}
STATUS = {"en": ["open", "escalated", "resolved"], "de": ["offen", "eskaliert", "erledigt"]}

ABOUT_PER_PERSON = 3
ABOUT_PER_DECOY = 2
FILLER_QUERIES = 300
NAMED_ANSWER_RATE = 0.5
CACHE_SOURCES = 3


@dataclass
class Query:
    entry_id: str
    lang: str
    text: str
    user_id: str | None
    person: Person | None  # who the question is about, if anyone
    role: str  # about | owner (self-service) | decoy | filler
    form: str
    surface: str | None


@dataclass
class SideCopies:
    files: SourceFileStore
    query_log: QueryLogStore
    cache: SemanticCache
    # ground truth per store location, in the same shape as the document ground truth
    truth: dict[str, list[Appearance]] = field(default_factory=dict)

    @property
    def stores(self) -> list:
        return [self.files, self.query_log, self.cache]


def _reference(p: Person, lang: str, rng: random.Random) -> tuple[str, str]:
    """How a staff member types the person into the chat box: (surface, form)."""
    choice = rng.choice(["full", "email", "salutation", "lowercase", "typo"])
    if choice == "email":
        return p.email, "standard"
    if choice == "salutation":
        return p.salutation(lang), "standard"
    if choice == "lowercase":
        return p.full.lower(), "lowercase"
    if choice == "typo" and len(p.last) >= 5:
        return f"{p.first} {typo(p.last, rng)}", "typo"
    return p.full, "standard"


def make_queries(dataset: Dataset, seed: int = 7) -> list[Query]:
    rng = random.Random(seed)
    queries: list[Query] = []

    def add(lang, text, user_id, person, role, form, surface):
        queries.append(Query("", lang, text, user_id, person, role, form, surface))

    for p in dataset.planted:
        for _ in range(ABOUT_PER_PERSON):
            surface, form = _reference(p, p.lang, rng)
            add(
                p.lang,
                rng.choice(ABOUT[p.lang]).format(ref=surface),
                None,
                p,
                "about",
                form,
                surface,
            )
        add(p.lang, rng.choice(SELF[p.lang]), p.person_id, p, "owner", "self_service", None)
    for d in (x for x in dataset.people if x.is_decoy):
        for _ in range(ABOUT_PER_DECOY):
            # Only the name: the decoy's own email would make it trivially a different person.
            add(
                d.lang,
                rng.choice(ABOUT[d.lang]).format(ref=d.full),
                None,
                d,
                "decoy",
                "standard",
                d.full,
            )
    for _ in range(FILLER_QUERIES):
        lang = rng.choice(("en", "de"))
        text = rng.choice(FILLER[lang]).format(
            n=rng.randint(0, 9), q=rng.randint(1, 4), topic=rng.choice(TOPICS[lang])
        )
        add(lang, text, None, None, "filler", "standard", None)

    rng.shuffle(queries)
    for i, q in enumerate(queries, 1):
        q.entry_id = f"q-{i:05d}"
    return queries


def _answer(q: Query, rng: random.Random) -> str:
    fields = {
        "n": rng.randint(1, 3),
        "ticket": rng.randint(4000, 6000),
        "status": rng.choice(STATUS[q.lang]),
    }
    if q.role == "filler":
        return ANSWER_FILLER[q.lang].format(**fields)
    if q.role == "owner":
        return ANSWER_SELF[q.lang].format(**fields)
    if rng.random() < NAMED_ANSWER_RATE:
        return ANSWER_NAMED[q.lang].format(name=q.person.full, **fields)
    return ANSWER_PRONOUN[q.lang].format(**fields)


def build(
    dataset: Dataset,
    vectors: QdrantStore,
    embedder: Embedder,
    workdir: Path,
    seed: int = 7,
) -> SideCopies:
    """Write source files and the query log under `workdir`, fill the cache in Qdrant.

    `vectors` must already hold the indexed documents: cache entries record the chunks that
    retrieval really returns for each question.
    """
    rng = random.Random(seed + 1)
    files = SourceFileStore(workdir / "sources")
    files.write((d.doc_id, d.text) for d in dataset.documents)

    log_path = workdir / "query_log.jsonl"
    log_path.unlink(missing_ok=True)
    log = QueryLogStore(log_path)
    queries = make_queries(dataset, seed)
    start = datetime(2026, 3, 1, 9, 0)
    for i, q in enumerate(queries):
        ts = (start + timedelta(minutes=17 * i)).isoformat()
        log.append(q.text, q.user_id, entry_id=q.entry_id, ts=ts)

    cache = SemanticCache(
        vectors.client, f"{vectors.collection}_cache", derived_location=vectors.location
    )
    cache.recreate(embedder.dim)
    q_vectors = embedder.embed([q.text for q in queries])

    by_doc: dict[str, list[Appearance]] = {}
    for a in dataset.appearances:
        by_doc.setdefault(a.doc_id, []).append(a)

    log_truth: list[Appearance] = []
    cache_truth: list[Appearance] = []
    for q, vec in zip(queries, q_vectors, strict=True):
        if q.person is not None:
            role = "decoy" if q.role == "decoy" else q.role
            log_truth.append(
                Appearance(q.entry_id, q.person.person_id, role, [q.surface or q.user_id], q.form)
            )

        sources = [c.chunk_id for c, _ in vectors.search(vec, CACHE_SOURCES)]
        cache_id = "c-" + q.entry_id.removeprefix("q-")
        cache.put(cache_id, q.text, vec, _answer(q, rng), sources)

        owners: dict[str, Appearance] = {}
        if q.person is not None and q.role in ("about", "decoy"):
            owners[q.person.person_id] = Appearance(
                cache_id, q.person.person_id, q.role, [q.surface], q.form
            )
        for cid in sources:
            for a in by_doc.get(cid.split("#")[0], []):
                owners.setdefault(
                    a.person_id,
                    Appearance(
                        cache_id,
                        a.person_id,
                        "decoy" if a.role == "decoy" else "derived",
                        [],
                        "derived",
                    ),
                )
        cache_truth += owners.values()

    doc_truth = list(dataset.appearances)
    return SideCopies(
        files,
        log,
        cache,
        truth={files.location: doc_truth, log.location: log_truth, cache.location: cache_truth},
    )
