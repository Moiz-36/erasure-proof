"""The deletion report: what was erased, how it was checked, and what the tool can't reach.

Decided in DECISIONS.md 005 (by the user, 2026-11-29). In short:

- **No personal data, no hashes of identifiers.** The report links to the person only through
  the company's own request ticket ID. Before anything is written, every ID that goes into the
  report is checked against the person's profile; one that contains an identifier (a file
  called "fred_hernandez.txt") is replaced by a keyed hash. A final check scans the whole
  report and refuses to write it if any identifier is still in it.
- **Content hashes are keyed** (HMAC-SHA256 of each deleted or redacted record's text before
  the change), with a key the company holds in its secret store (`ERASURE_PROOF_CONTENT_KEY`).
  The tool reads it at runtime and never writes it. Without a key, content hashes are left
  out and the report lists that as a gap.
- **A plain SHA-256 hash chain**, no key: each entry's hash covers the previous entry's hash and
  its own content. The last entry closes the report; its hash is the **root**.
- **The root goes out with the erasure confirmation**, to the person and the DPO. The chain
  alone only proves the file is consistent; their copy of the root proves it is the original.
- **A report is closed once its root is sent.** Later events (a backup expiring, a snapshot
  deleted) go into a follow-up report whose first entry names the previous report and root.

One JSON object per line:

  {"seq": 0, "type": "header", "ts": "...", "data": {...}, "prev": "000…0", "hash": "…"}

hash = sha256(prev + canonical JSON of {seq, type, ts, data}). Canonical JSON: sorted keys, no
spaces, UTF-8.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from erasure_proof.erase import NEAR_COPY_THRESHOLD
from erasure_proof.find.content import find_in_text
from erasure_proof.pipeline import Run
from erasure_proof.profile import Profile
from erasure_proof.stores.qdrant import point_id
from erasure_proof.verify import SIMILARITY_THRESHOLD
from erasure_proof.verify.names import has_strong

CONTENT_KEY_ENV = "ERASURE_PROOF_CONTENT_KEY"
GENESIS = "0" * 64
FORMAT = "erasure-proof-report/1"


# ---- keys and hashes ----------------------------------------------------------------------


def content_key() -> bytes | None:
    """The company's content-hash key, from the environment. None if it isn't set."""
    raw = os.environ.get(CONTENT_KEY_ENV, "").strip()
    return bytes.fromhex(raw) if raw else None


def content_hasher(key: bytes) -> Callable[[str], str]:
    """HMAC-SHA256 of a record's text. Chunks are long and unguessable; the key stops an
    outsider from testing guesses against the report."""

    def h(text: str) -> str:
        return hmac.new(key, text.encode("utf-8"), hashlib.sha256).hexdigest()

    return h


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def entry_hash(prev: str, seq: int, type_: str, ts: str, data: Mapping[str, Any]) -> str:
    body = canonical({"seq": seq, "type": type_, "ts": ts, "data": data})
    return hashlib.sha256((prev + body).encode("utf-8")).hexdigest()


# ---- writing ------------------------------------------------------------------------------


class ReportError(Exception):
    pass


@dataclass
class Report:
    """A report being written. `close()` seals it; nothing can be added after that."""

    entries: list[dict] = field(default_factory=list)
    closed: bool = False

    @property
    def root(self) -> str | None:
        return self.entries[-1]["hash"] if self.closed else None

    @property
    def report_id(self) -> str:
        return self.entries[0]["data"]["report_id"]

    def add(self, type_: str, data: Mapping[str, Any], ts: str | None = None) -> dict:
        if self.closed:
            raise ReportError("the report is closed; record later events in a follow-up report")
        seq = len(self.entries)
        prev = self.entries[-1]["hash"] if self.entries else GENESIS
        ts = ts or _now()
        data = dict(data)
        e = {"seq": seq, "type": type_, "ts": ts, "data": data, "prev": prev}
        e["hash"] = entry_hash(prev, seq, type_, ts, data)
        self.entries.append(e)
        return e

    def close(self, data: Mapping[str, Any]) -> str:
        self.add("close", data)
        self.closed = True
        return self.entries[-1]["hash"]

    def write(self, out_dir: Path) -> Path:
        if not self.closed:
            raise ReportError("close the report before writing it")
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.report_id}.jsonl"
        if path.exists():
            raise ReportError(f"{path} exists: a closed report is never rewritten")
        with path.open("x", encoding="utf-8", newline="\n") as f:
            for e in self.entries:
                f.write(canonical(e) + "\n")
        return path


def start(ticket_id: str, previous: VerifiedReport | None = None) -> Report:
    r = Report()
    data: dict[str, Any] = {
        "format": FORMAT,
        "report_id": str(uuid.uuid4()),
        "ticket_id": ticket_id,
        "tool": f"erasure-proof {_tool_version()}",
    }
    if previous is not None:
        data["previous_report_id"] = previous.report_id
        data["previous_root"] = previous.root
    r.add("header", data)
    return r


def from_run(
    run: Run,
    profile: Profile,
    ticket_id: str,
    *,
    vectors_location: str,
    reviewer_id: str | None = None,
    has_content_key: bool = False,
    id_key: bytes | None = None,
) -> Report:
    """Build and close the report of one erasure run.

    `profile` is used only to keep identifiers *out* of the report: IDs are screened against
    it, and the finished report is scanned for it. It is never written.
    `id_key`: keys the hash that replaces an ID containing an identifier: the content key, so
    the company can confirm which file an entry was (DECISIONS.md 005.4). Without one, a
    random key per report.
    """
    scrub = _Scrubber(profile, id_key)
    r = start(scrub(ticket_id, "ticket_id"))
    for n, rnd in enumerate(run.rounds, 1):
        for s in rnd.plan.steps:
            data = {
                "round": n,
                **scrub.location(s.location, s.chunk_id, vectors_location),
                "action": s.action,
                "reason": s.reason,
                "matches": _matches(s.hits),
                "content_hash": rnd.content_hashes.get((s.location, s.chunk_id)),
            }
            if (s.location, s.chunk_id) in run.reviewed:
                data["decided_by"] = reviewer_id or "reviewer"
            r.add("action", data)
        for loc, cid in rnd.applied.stale:
            r.add("stale", {"round": n, **scrub.location(loc, cid, vectors_location)})
        for q in rnd.plan.questions:
            answer = (
                "delete" if q in run.deleted_copies else "keep" if q in run.answered else "open"
            )
            r.add(
                "near_copy",
                {
                    "round": n,
                    **scrub.location(q.location, q.chunk_id, vectors_location),
                    "copy_of": scrub(q.copy_of, "chunk_id"),
                    "score": round(q.score, 4),
                    "threshold": NEAR_COPY_THRESHOLD,
                    "answer": answer,
                    **({"decided_by": reviewer_id or "reviewer"} if answer != "open" else {}),
                },
            )
        for p in rnd.verification.probes:
            r.add(
                "probe",
                {
                    "round": n,
                    "name": p.name,
                    "status": p.status,
                    "checked": p.checked,
                    "threshold": _THRESHOLDS.get(p.name),
                    "details": [scrub(d, "probe_detail") for d in p.details],
                },
            )
    for (loc, cid), yes in sorted(run.reviewed.items()):
        if not yes:
            r.add(
                "review",
                {
                    **scrub.location(loc, cid, vectors_location),
                    "decision": "not this person",
                    "decided_by": reviewer_id or "reviewer",
                },
            )
    for g in gaps(run, has_content_key):
        r.add("gap", {k: scrub(v, k) if isinstance(v, str) else v for k, v in g.items()})
    r.close(
        {
            "complete": run.complete,
            "rounds": len(run.rounds),
            "seconds": round(run.seconds, 2),
            "ids_replaced": scrub.replaced,
        }
    )
    assert_no_identifiers(r.entries, profile)
    return r


_THRESHOLDS = {"similarity": SIMILARITY_THRESHOLD}


def gaps(run: Run, has_content_key: bool) -> list[dict]:
    """What the tool did not or could not erase. Listed, never hidden (005, 017)."""
    out: list[dict] = []
    left = {(h.location, h.chunk_id) for h in run.review}
    if left:
        out.append(
            {
                "kind": "review_pending",
                "count": len(left),
                "what": "records with a name only, left for a human; not erased",
            }
        )
    open_q = run.open_questions
    if open_q:
        out.append(
            {
                "kind": "near_copy_open",
                "count": len(open_q),
                "what": "redacted near-copies of the person's documents; whole deletion not decided",
            }
        )
    for loc, status in sorted(run.physical.items()):
        out.append({"kind": "physical", "location": loc, "what": status})
        out.append(
            {
                "kind": "write_ahead_log",
                "location": loc,
                "what": "the original writes stay in the WAL until later writes rotate it out "
                "(wal_capacity_mb)",
            }
        )
    for loc, names in sorted(run.snapshots.items()):
        for name in names:
            out.append(
                {
                    "kind": "snapshot",
                    "location": loc,
                    "snapshot": name,
                    "what": "may predate this erasure and still hold the person; not deleted",
                }
            )
    out.append(
        {
            "kind": "below_database",
            "what": "freed blocks in the filesystem or SSD; out of scope for any database tool",
        }
    )
    out.append(
        {
            "kind": "outside_tool",
            "what": "stores not given to the tool (backups, exports, other systems) were not "
            "searched",
        }
    )
    if not has_content_key:
        out.append(
            {
                "kind": "no_content_key",
                "what": f"{CONTENT_KEY_ENV} was not set, so no content hashes were made",
            }
        )
    if not run.complete:
        out.append({"kind": "incomplete", "what": "Verify still failed after the last round"})
    return out


def followup(previous: VerifiedReport, events: Iterable[Mapping[str, str]]) -> Report:
    """A new report for events after `previous` was closed. Its header names the old root."""
    r = start(previous.ticket_id, previous)
    for e in events:
        r.add("event", dict(e))
    r.close({"events": len(r.entries) - 1})
    return r


def confirmation(r: Report) -> str:
    """The text to send with the erasure confirmation, to the person and the DPO."""
    return (
        f"Erasure report {r.report_id} for request {r.entries[0]['data']['ticket_id']}\n"
        f"Root hash: {r.root}\n\n"
        "Keep this. It identifies the original deletion report: if the report is ever "
        "questioned, this hash shows which version is genuine.\n"
    )


# ---- checking -----------------------------------------------------------------------------


@dataclass
class VerifiedReport:
    ok: bool
    problems: list[str]
    report_id: str = ""
    ticket_id: str = ""
    root: str = ""
    entries: int = 0
    previous_root: str | None = None


def verify_report(path: Path, expected_root: str | None = None) -> VerifiedReport:
    """Check the chain. With `expected_root` (the copy that was sent out), also that this is
    the original, not a consistent rewrite."""
    problems: list[str] = []
    entries = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                problems.append(f"line {i + 1}: not JSON")
    if not entries:
        return VerifiedReport(False, ["empty report"])
    prev = GENESIS
    for i, e in enumerate(entries):
        if e.get("seq") != i:
            problems.append(f"entry {i}: seq {e.get('seq')} out of order")
        if e.get("prev") != prev:
            problems.append(f"entry {i}: does not link to the entry before it")
        want = entry_hash(
            e.get("prev", ""), e.get("seq"), e.get("type"), e.get("ts"), e.get("data")
        )
        if e.get("hash") != want:
            problems.append(f"entry {i}: hash does not match its content")
        prev = e.get("hash", "")
    head, last = entries[0], entries[-1]
    if head.get("type") != "header" or head.get("data", {}).get("format") != FORMAT:
        problems.append("first entry is not a report header")
    if last.get("type") != "close":
        problems.append("the report is not closed")
    if any(e.get("type") == "close" for e in entries[:-1]):
        problems.append("entries were added after the report was closed")
    root = last.get("hash", "")
    if expected_root is not None and root != expected_root.strip().lower():
        problems.append("root hash differs from the one sent out: this is not the original")
    data = head.get("data", {})
    return VerifiedReport(
        not problems,
        problems,
        data.get("report_id", ""),
        data.get("ticket_id", ""),
        root,
        len(entries),
        data.get("previous_root"),
    )


def assert_no_identifiers(entries: Sequence[dict], profile: Profile) -> None:
    """Refuse a report that contains any of the person's identifiers, in any field."""
    text = "\n".join(canonical(e["data"]) for e in entries)
    if find_in_text(text, profile) or has_strong(text, profile):
        raise ReportError("the report would contain the person's identifiers; not written")


# ---- helpers ------------------------------------------------------------------------------


class _Scrubber:
    """Replace any ID that contains one of the person's identifiers by a keyed hash."""

    def __init__(self, profile: Profile, key: bytes | None) -> None:
        self.profile = profile
        self.key = key or os.urandom(32)  # without a key: unlinkable, still unique per run
        self.replaced = 0

    def __call__(self, value: str, what: str) -> str:
        if not (find_in_text(value, self.profile) or has_strong(value, self.profile)):
            return value
        self.replaced += 1
        digest = hmac.new(self.key, f"{what}\x00{value}".encode(), hashlib.sha256).hexdigest()
        return f"id-hmac:{digest[:32]}"

    def location(self, location: str, chunk_id: str, vectors_location: str) -> dict[str, str]:
        out = {"location": self(location, "location"), "chunk_id": self(chunk_id, "chunk_id")}
        if location == vectors_location:
            out["point_id"] = point_id(chunk_id)  # a uuid5: no text of the ID survives
        return out


def _matches(hits) -> list[dict]:
    """Match type and confidence of each hit, without the matched text."""
    seen = {(h.source, h.kind, h.rule, h.confidence, h.spread) for h in hits}
    return [
        {"source": s, "kind": k, "rule": r, "confidence": c, **({"spread": True} if sp else {})}
        for s, k, r, c, sp in sorted(seen)
    ]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _tool_version() -> str:
    try:
        return version("erasure-proof")
    except PackageNotFoundError:
        return "dev"
