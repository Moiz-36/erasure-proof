"""How noisy is Verify's names probe (012.3c)? Every flag judged against the ground truth.

The tool erases every planted person (no reviewer, so name-only mentions stay in review, as in
the `tool` row of the baseline). The last round's names probe flags chunks. Each flag is one of:

  real       the chunk's document still contains how the person was written (ground truth):
             the probe saw something that really is still there. Mostly the review list.
  namesake   the document is a decoy's: someone else with the same name. Expected for a name
             check, and why a name alone is only a warn.
  false      neither: spaCy tagged something else as the person (a false alarm).

Counted per flag (fail or warn) and per language of the flagged chunk.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

from benchmark.dataset import Dataset
from benchmark.find_eval import request_profile
from erasure_proof.embed import Embedder
from erasure_proof.ingest import index, to_chunks
from erasure_proof.pipeline import erase_person
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.verify.names import Recogniser


@dataclass
class NamesResult:
    requests: int = 0
    outputs_checked: int = 0
    requests_failed_by_names: int = 0
    # "fail/real", "warn/namesake", ... -> count
    flags: dict[str, int] = field(default_factory=dict)
    by_lang: dict[str, int] = field(default_factory=dict)  # "de/false" -> count
    # Real flags on chunks Find didn't list for review at all: what only the second method saw.
    real_missed_by_find: int = 0
    missed_by_form: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def run(dataset: Dataset, store: QdrantStore, embedder: Embedder, names: Recogniser) -> NamesResult:
    docs = [asdict(d) for d in dataset.documents]
    index(store, embedder, to_chunks(docs))
    lang = {d.doc_id: d.lang for d in dataset.documents}
    decoy_names = {p.full for p in dataset.people if p.is_decoy}

    out = NamesResult()
    flags: Counter = Counter()
    by_lang: Counter = Counter()
    missed: Counter = Counter()
    for p in dataset.planted:
        r = erase_person(request_profile(p), [store], store, embedder, names=names)
        probe = next(x for x in r.rounds[-1].verification.probes if x.name == "names")
        out.requests += 1
        out.outputs_checked += probe.checked
        out.requests_failed_by_names += probe.status == "fail"

        remaining = {c.doc_id: c.text for c in store.iter_chunks()}
        in_review = {h.doc_id for h in r.review}
        mine = {a.doc_id: a for a in dataset.appearances if a.person_id == p.person_id}
        decoy_docs = {
            a.doc_id for a in dataset.appearances if a.role == "decoy" and p.full in decoy_names
        }
        for detail in probe.details:
            status, label = detail.split(": ", 1)
            if not label.startswith("question"):
                continue  # answers aren't generated here
            doc_id = label.rsplit(" ", 1)[1].split("#")[0]
            text = remaining.get(doc_id, "")
            if doc_id in mine and any(s in text for s in mine[doc_id].surfaces):
                kind = "real"
            elif doc_id in decoy_docs:
                kind = "namesake"
            else:
                kind = "false"
            flags[f"{status}/{kind}"] += 1
            if kind == "real" and doc_id not in in_review:
                out.real_missed_by_find += 1
                missed[mine[doc_id].form] += 1
            by_lang[f"{lang.get(doc_id, '?')}/{kind}"] += 1
    out.flags = dict(flags)
    out.by_lang = dict(by_lang)
    out.missed_by_form = dict(missed)
    return out
