"""Re-ingestion: after all 50 people are erased, the whole dataset is uploaded again.

How much of them would be indexed again, per gate? Scored on the document ground truth, as
everywhere (006): an appearance comes back if its document is indexed and still contains how
the person was written.

Three versions of the re-upload, because real re-uploads differ:
  identical        a sync re-sends the same documents, owner tags included
  edited           one line added ("Re-sent from the archive."), owner tags included
  edited, untagged the same edit, from raw files that carry no owner tag

Four gates:
  none             index everything (what happens today without a gate)
  doc-hash         block documents whose exact text was in an erased person's documents
                   (the best case for a hash block-list: every touched document is on it)
  plain            the suppression gate with plain profiles (018)
  hashed           the suppression gate with keyed tokens only (018)

Collateral: namesake documents blocked or changed, and documents with no planted person
blocked or changed (both should be 0).
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import asdict, dataclass, field

from benchmark.dataset import Dataset
from benchmark.find_eval import request_profile
from erasure_proof.ingest import to_chunks
from erasure_proof.records import Chunk
from erasure_proof.suppress import HashedGate, ProfileGate, screen, tokens_for

EDIT = "\n\nRe-sent from the archive."
VERSIONS = ("identical", "edited", "edited, untagged")
GATES = ("none", "doc-hash", "plain", "hashed")


@dataclass
class ReingestResult:
    version: str
    gate: str
    appearances: int = 0
    back: int = 0
    back_by_form: dict[str, int] = field(default_factory=dict)
    blocked: int = 0
    redacted: int = 0
    review: int = 0
    decoy_docs_changed: int = 0
    decoy_docs: int = 0
    other_docs_changed: int = 0
    seconds: float = 0.0

    @property
    def back_rate(self) -> float:
        return self.back / self.appearances if self.appearances else 0.0

    def to_dict(self) -> dict:
        return asdict(self) | {"back_rate": self.back_rate}


def _version(dataset: Dataset, version: str) -> list[Chunk]:
    docs = []
    for d in dataset.documents:
        row = asdict(d)
        if version != "identical":
            row["text"] = row["text"] + EDIT
        if version == "edited, untagged":
            row["owner_id"] = None
        docs.append(row)
    return to_chunks(docs)


def run(dataset: Dataset, versions=VERSIONS, gates=GATES) -> list[ReingestResult]:
    key = b"\x01" * 32  # fixed so the benchmark is repeatable; a real list uses a random key
    profiles = [request_profile(p) for p in dataset.planted]
    gate_sets = {
        "plain": [ProfileGate(p) for p in profiles],
        "hashed": [
            HashedGate({k: set(v) for k, v in tokens_for(p, key).items()}, key) for p in profiles
        ],
    }
    planted = {p.person_id for p in dataset.planted}
    apps = [a for a in dataset.appearances if a.person_id in planted]
    touched = {a.doc_id for a in apps}
    erased_hashes = {
        hashlib.sha256(d.text.encode()).hexdigest()
        for d in dataset.documents
        if d.doc_id in touched
    }
    decoy_docs = {a.doc_id for a in dataset.appearances if a.role == "decoy"} - touched

    results = []
    for version in versions:
        chunks = _version(dataset, version)
        sent = {c.doc_id: c.text for c in chunks}
        for gate in gates:
            r = ReingestResult(version, gate, appearances=len(apps), decoy_docs=len(decoy_docs))
            t0 = time.perf_counter()
            if gate == "none":
                indexed = sent
            elif gate == "doc-hash":
                indexed = {
                    c.doc_id: c.text
                    for c in chunks
                    if hashlib.sha256(c.text.encode()).hexdigest() not in erased_hashes
                }
                r.blocked = len(chunks) - len(indexed)
            else:
                s = screen(chunks, gate_sets[gate])
                indexed = {c.doc_id: c.text for c in s.index}
                r.blocked, r.redacted, r.review = len(s.blocked), len(s.redacted), len(s.review)
            r.seconds = time.perf_counter() - t0

            forms: Counter = Counter()
            for a in apps:
                text = indexed.get(a.doc_id)
                if text is not None and any(x in text for x in a.surfaces):
                    r.back += 1
                    forms[a.form] += 1
            r.back_by_form = dict(forms)
            changed = {d for d in sent if indexed.get(d) != sent[d]}
            r.decoy_docs_changed = len(changed & decoy_docs)
            r.other_docs_changed = len(changed - touched - decoy_docs)
            results.append(r)
    return results
