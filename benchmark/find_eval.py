"""Find recall and precision, scored against the ground truth.

Scored per (person, document): did Find flag the document for this person, and at which
confidence? Counted separately:

  recall (high)     share of real appearances Find flagged high. Erase acts only on these.
  recall (any)      share of real appearances flagged high or review. What a human sees.
  false positives   documents flagged for a person who isn't in them, by confidence. A high false
                    positive is the dangerous kind: it would delete someone else's data.
  review load       how many documents a human has to look at.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

from benchmark.dataset import Appearance, Dataset, Person
from erasure_proof.find import Hit, find
from erasure_proof.profile import Profile
from erasure_proof.stores.base import Store


def request_profile(p: Person) -> Profile:
    """What an erasure request hands the tool: the person's raw identifiers and customer ID."""
    return Profile(
        first_name=p.first,
        last_name=p.last,
        emails=[p.email],
        phones=[p.phone],
        ibans=[p.iban],
        customer_ids=[p.person_id],
        gender=p.gender,  # from the CRM record, as a real request would have it (008)
    )


@dataclass
class PersonFind:
    person_id: str
    appearances: int
    found_high: int
    found_review: int
    missed: list[str]  # doc_ids
    missed_by_role: dict[str, int]
    by_form: dict[str, list[int]]  # form -> [found (any confidence), total]
    fp_high: list[str]  # doc_ids flagged high that don't contain this person
    fp_review: list[str]


@dataclass
class FindResult:
    people: list[PersonFind] = field(default_factory=list)

    def _sum(self, attr: str) -> int:
        return sum(
            len(getattr(p, attr)) if isinstance(getattr(p, attr), list) else getattr(p, attr)
            for p in self.people
        )

    @property
    def appearances(self) -> int:
        return self._sum("appearances")

    @property
    def recall_high(self) -> float:
        return self._sum("found_high") / self.appearances

    @property
    def recall_any(self) -> float:
        return (self._sum("found_high") + self._sum("found_review")) / self.appearances

    def recall_by_form(self) -> dict[str, tuple[int, int]]:
        """form -> (found, total), summed over people."""
        out: dict[str, list[int]] = {}
        for p in self.people:
            for form, (found, total) in p.by_form.items():
                acc = out.setdefault(form, [0, 0])
                acc[0] += found
                acc[1] += total
        return {f: (a, b) for f, (a, b) in sorted(out.items())}

    @property
    def fp_high(self) -> int:
        return self._sum("fp_high")

    @property
    def fp_review(self) -> int:
        return self._sum("fp_review")

    @property
    def review_load(self) -> int:
        return self._sum("found_review") + self.fp_review

    def to_dict(self) -> dict:
        return asdict(self) | {
            "recall_high": self.recall_high,
            "recall_any": self.recall_any,
            "fp_high": self.fp_high,
            "fp_review": self.fp_review,
            "review_load": self.review_load,
            "recall_by_form": self.recall_by_form(),
        }


def evaluate_find(stores: Sequence[Store], dataset: Dataset) -> FindResult:
    """Find over `stores`, scored against the document ground truth (hits merged by doc_id)."""
    hits = {p.person_id: find(request_profile(p), stores) for p in dataset.planted}
    return score(dataset, dataset.appearances, hits)


def evaluate_locations(
    stores: Sequence[Store],
    dataset: Dataset,
    truth: dict[str, Sequence[Appearance]],
    provenance: bool = True,
) -> dict[str, FindResult]:
    """Run Find once per person over all stores together, then score each store on its own.

    All stores go into one Find call, because a derived record (a cache entry) is only flagged
    through the hits in the store it was built from.
    """
    hits = {
        p.person_id: find(request_profile(p), stores, provenance=provenance)
        for p in dataset.planted
    }
    return {
        location: score(
            dataset,
            rows,
            {pid: [h for h in hs if h.location == location] for pid, hs in hits.items()},
        )
        for location, rows in truth.items()
    }


def score(
    dataset: Dataset, truth_rows: Sequence[Appearance], hits_by_person: dict[str, list[Hit]]
) -> FindResult:
    result = FindResult()
    for p in dataset.planted:
        mine = [a for a in truth_rows if a.person_id == p.person_id]
        truth = {a.doc_id: a.role for a in mine}
        hits = hits_by_person[p.person_id]

        # A document's confidence is the best confidence of any hit in it.
        flagged: dict[str, str] = {}
        for h in hits:
            if flagged.get(h.doc_id) != "high":
                flagged[h.doc_id] = h.confidence

        missed = [d for d in truth if d not in flagged]
        missed_by_role: dict[str, int] = {}
        for d in missed:
            missed_by_role[truth[d]] = missed_by_role.get(truth[d], 0) + 1

        forms = {a.doc_id: a.form for a in mine}
        by_form: dict[str, list[int]] = {}
        for d, form in forms.items():
            counts = by_form.setdefault(form, [0, 0])
            counts[0] += d in flagged
            counts[1] += 1

        result.people.append(
            PersonFind(
                person_id=p.person_id,
                appearances=len(truth),
                found_high=sum(1 for d in truth if flagged.get(d) == "high"),
                found_review=sum(1 for d in truth if flagged.get(d) == "review"),
                missed=missed,
                missed_by_role=missed_by_role,
                by_form=by_form,
                fp_high=sorted(d for d, c in flagged.items() if d not in truth and c == "high"),
                fp_review=sorted(d for d, c in flagged.items() if d not in truth and c == "review"),
            )
        )
    return result
