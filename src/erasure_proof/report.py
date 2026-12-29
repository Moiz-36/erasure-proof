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

import getpass
import hashlib
import hmac
import json
import os
import re
import socket
import tempfile
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from erasure_proof import number_words
from erasure_proof.erase import NEAR_COPY_THRESHOLD
from erasure_proof.find.content import NUMBER_SEP, find_in_text
from erasure_proof.pipeline import Run
from erasure_proof.profile import Profile, iban_key, name_key
from erasure_proof.stores.qdrant import point_id
from erasure_proof.suppress import EMAIL_SHAPE
from erasure_proof.verify import SIMILARITY_THRESHOLD
from erasure_proof.verify.names import has_strong

CONTENT_KEY_ENV = "ERASURE_PROOF_CONTENT_KEY"
GENESIS = "0" * 64
FORMAT = "erasure-proof-report/1"


# ---- keys and hashes ----------------------------------------------------------------------


MIN_KEY_BYTES = 32  # FINDINGS T7: 256 bits, like the suppression keys


def content_key() -> bytes | None:
    """The company's content-hash key, from the environment. None if it isn't set.

    Raises ValueError if it isn't hex or is shorter than 32 bytes (T7): a short key lets anyone
    holding a report brute-force the key, then test guesses against its hashes.
    """
    raw = os.environ.get(CONTENT_KEY_ENV, "").strip()
    if not raw:
        return None
    try:
        key = bytes.fromhex(raw)
    except ValueError:
        raise ValueError(f"{CONTENT_KEY_ENV} is not valid hex") from None
    if len(key) < MIN_KEY_BYTES:
        raise ValueError(
            f"{CONTENT_KEY_ENV} is {len(key)} bytes; it must be at least {MIN_KEY_BYTES} bytes "
            f"({MIN_KEY_BYTES * 2} hex characters)"
        )
    return key


def content_hasher(key: bytes) -> Callable[[str], str]:
    """HMAC-SHA256 of a record's text. Chunks are long and unguessable; the key stops an
    outsider from testing guesses against the report."""

    def h(text: str) -> str:
        # G6: a damaged log line holds lone surrogates; plain UTF-8 refuses them.
        return hmac.new(key, text.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()

    return h


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _writable(value: Any) -> Any:
    """`value` with anything UTF-8 can't write as an escape: "r\\udce9sum" (G13).

    Python shows a file name that isn't valid UTF-8 (a Latin-1 name on Linux) with lone
    surrogates. Left in, the report can't be hashed, and it is made after the erasure.
    """
    if isinstance(value, str):
        return value.encode("utf-8", "backslashreplace").decode("utf-8")
    if isinstance(value, Mapping):
        return {k: _writable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_writable(v) for v in value]
    return value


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
        data = _writable(data)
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
        # Atomic (FINDINGS F6): written in full to a temporary file, then linked into place.
        # A crash or a full disk halfway leaves no partial report, and os.link refuses to
        # replace an existing file, so a closed report is still never overwritten.
        tmp = path.with_suffix(".jsonl.tmp")
        try:
            with tmp.open("w", encoding="utf-8", newline="\n") as f:
                for e in self.entries:
                    f.write(canonical(e) + "\n")
                f.flush()
                os.fsync(f.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError as e:
                raise ReportError(f"{path} exists: a closed report is never rewritten") from e
            except OSError:
                # No hard links (FAT/exFAT, some network shares): checked above that no report
                # has this name, so moving the complete temporary file into place is safe.
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return path

    def lines(self) -> list[str]:
        """The report as it would be written, for when the file itself can't be (E2)."""
        return [canonical(e) for e in self.entries]


def check_writable(out_dir: Path) -> None:
    """Raise OSError unless a report can be written to `out_dir` (FINDINGS E2).

    Called before the erasure, so a bad folder stops the run while nothing has changed yet.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fd, probe = tempfile.mkstemp(dir=out_dir, prefix=".write-check-")
    os.close(fd)
    Path(probe).unlink()


JOURNAL_SUFFIX = ".inprogress"


def journal_path(out_dir: Path, ticket_id: str) -> Path:
    """Where the run journal for one ticket lives (FINDINGS E24, F17).

    Named by a hash of the ticket, so the name says nothing; the ticket itself is inside.
    """
    name = hashlib.sha256(ticket_id.encode("utf-8")).hexdigest()[:16]
    return out_dir / f"{name}{JOURNAL_SUFFIX}"


def begin_journal(
    out_dir: Path, ticket_id: str, operator: str | None = None, person: Sequence[str] = ()
) -> dict | None:
    """Mark a run as started, just before its first change. Returns the earlier run's journal
    if one for this ticket was never closed (that run was interrupted), else None.

    An interrupted run is what a crash, Ctrl-C or a lost connection leaves: part erased and no
    report. The re-run finishes the job, and its report names the run it resumed, so the gap in
    the record is visible. The earliest start is kept: a journal is never overwritten.
    `person`: keyed tokens of the request's strong identifiers (suppress.request_tokens), so
    only a re-run for the same person can finish this one (G3). Nothing readable: ticket, start
    time, operator, tokens. Deleted once a run closes it.
    """
    earlier = read_journal(out_dir, ticket_id)
    if earlier is not None:
        if not earlier.get("changed"):
            # A5: that run never touched anyone. Whoever this one is for is who a later run must
            # match; the first may have been a typo.
            _update_journal(out_dir, ticket_id, person=list(person))
        return earlier
    path = journal_path(out_dir, ticket_id)
    data = {
        "ticket_id": ticket_id,
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "operator": operator or default_operator(),
        "changed": False,  # set by mark_changed before the first record changes
        "person": list(person),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_journal(path, data)
    return None


def _write_journal(path: Path, data: dict) -> None:
    tmp = path.with_suffix(JOURNAL_SUFFIX + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(data))
        f.flush()
        os.fsync(f.fileno())  # a power cut after the first delete must not lose it
    os.replace(tmp, path)


def read_journal(out_dir: Path, ticket_id: str) -> dict | None:
    """The journal of an earlier run of this ticket that never wrote its report, or None."""
    path = journal_path(out_dir, ticket_id)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def mark_changed(out_dir: Path, ticket_id: str) -> None:
    """Record in the journal that the run is about to change its first record (E24).

    A run that died before this changed nothing in the stores, so a re-run that finds nothing
    is still treated as a possible typo (E1). One that died after it had erased something.
    """
    _update_journal(out_dir, ticket_id, changed=True)


def mark_incomplete(out_dir: Path, ticket_id: str, report_id: str) -> None:
    """Keep the journal of a run that ended `incomplete` (G3).

    Its report says what to fix and to re-run the ticket. By then the records are gone, so
    without the journal the re-run would only say "nothing found" and never be confirmable.
    """
    _update_journal(out_dir, ticket_id, incomplete_report=report_id)


def _update_journal(out_dir: Path, ticket_id: str, **new: Any) -> None:
    path = journal_path(out_dir, ticket_id)
    _write_journal(path, {**json.loads(path.read_text(encoding="utf-8")), **new})


def end_journal(out_dir: Path, ticket_id: str) -> None:
    """The run's report is written: the run is no longer in progress."""
    journal_path(out_dir, ticket_id).unlink(missing_ok=True)


def key_id(key: bytes) -> str:
    """A stable name for a content key that doesn't reveal it (FINDINGS E26).

    After a key rotation, a report's `id-hmac` values only make sense with the key that made
    them; this says which one. An HMAC of a fixed label, so nothing about the key leaks.
    """
    return hmac.new(key, b"erasure-proof content key id", hashlib.sha256).hexdigest()[:16]


def days_used(received: date, today: date | None = None) -> int:
    """Days since the request arrived (E27). The calendar date in UTC, like the timestamps."""
    return ((today or datetime.now(UTC).date()) - received).days


def default_operator() -> str:
    """Who ran this, for the report header (FINDINGS T2): `user@host`.

    Some containers have no login name (no passwd entry); then "unknown", so the run isn't
    stopped for it. It's what the OS says, not an authenticated identity: pass --operator to
    name the person or team the company holds responsible.
    """
    try:
        user = getpass.getuser()
    except (OSError, KeyError, ImportError):
        user = "unknown"
    return f"{user}@{socket.gethostname()}"


def start(
    ticket_id: str,
    previous: VerifiedReport | None = None,
    content_key_id: str | None = None,
    operator: str | None = None,
    received: date | None = None,
    resumed: Mapping[str, str] | None = None,
    suppressed: bool | None = None,
) -> Report:
    r = Report()
    data: dict[str, Any] = {
        "format": FORMAT,
        "report_id": str(uuid.uuid4()),
        "ticket_id": ticket_id,
        "operator": operator or default_operator(),  # T2: who ran it
        "tool": f"erasure-proof {_tool_version()}",
    }
    if received is not None:  # E27: GDPR Art. 12(3) gives one month from receipt
        data["request_received"] = received.isoformat()
    if resumed is not None and "incomplete_report" in resumed:  # G3: finishes a reported run
        data["finishes_incomplete_report"] = resumed["incomplete_report"]
    elif resumed is not None:  # E24: this run finishes one that was interrupted, with no report
        data["resumes_interrupted_run"] = dict(resumed)
    if content_key_id:
        data["content_key_id"] = content_key_id
    if suppressed is not None:  # COMPLIANCE C5: the person is told a token of them is kept
        data["suppressed"] = suppressed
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
    operator: str | None = None,
    received: date | None = None,
    resumed: Mapping[str, str] | None = None,
    suppressed: bool = False,
    similar_emails: Sequence[bool] = (),
) -> Report:
    """Build and close the report of one erasure run.

    `profile` is used only to keep identifiers *out* of the report: IDs are screened against
    it, and the finished report is scanned for it. It is never written.
    `id_key`: keys the hash that replaces an ID containing an identifier: the content key, so
    the company can confirm which file an entry was (DECISIONS.md 005.4). Without one, a
    random key per report.
    `similar_emails`: for each address with "_" before the person's, whether the operator said it is
    theirs too. The address itself is never written.
    """
    scrub = _Scrubber(profile, id_key, run.point_ids, run.cited_ids)
    r = start(
        scrub(ticket_id, "ticket_id"),
        content_key_id=key_id(id_key) if id_key else None,
        operator=scrub(operator or default_operator(), "operator"),
        received=received,
        resumed=(
            {k: v for k, v in resumed.items() if k in ("started", "incomplete_report")}
            | {"operator": scrub(resumed["operator"], "operator")}
            if resumed
            else None
        ),
        suppressed=suppressed,
    )
    for theirs in similar_emails:
        decision = "this person" if theirs else "another person"
        r.add("similar_email", {"decision": decision, "decided_by": "operator"})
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
            "status": status(run),
            "complete": run.complete,
            "rounds": len(run.rounds),
            "seconds": round(run.seconds, 2),
            "ids_replaced": scrub.replaced,
            **({"days_used": days_used(received)} if received is not None else {}),
        }
    )
    assert_no_identifiers(r.entries, profile)
    return r


_THRESHOLDS = {"similarity": SIMILARITY_THRESHOLD}


PENDING_REVIEW = "complete_pending_review"
CONFIRMABLE = ("complete", PENDING_REVIEW)  # COMPLIANCE C1: only these get a confirmation


def status(run: Run) -> str:
    """What the confirmation may say (FINDINGS E1, COMPLIANCE C1): 'complete',
    'complete_pending_review' (Verify passed, but records still wait for a human),
    'incomplete' or 'nothing_found'."""
    if run.nothing_found:
        return "nothing_found"
    if not run.complete:
        return "incomplete"
    return PENDING_REVIEW if pending(run) else "complete"


def pending(run: Run) -> int:
    """Records a human still has to decide on: name-only hits and open near-copy questions."""
    return len({(h.location, h.chunk_id) for h in run.review}) + len(run.open_questions)


def gaps(run: Run, has_content_key: bool) -> list[dict]:
    """What the tool did not or could not erase. Listed, never hidden (005, 017)."""
    out: list[dict] = []
    left = {(h.location, h.chunk_id) for h in run.review}
    if left:
        out.append(
            {
                "kind": "review_pending",
                "count": len(left),
                "what": "records with a name only, or whose document ID others use too, left for a "
                "human; not erased",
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
    for loc, why in sorted(run.snapshots_unknown.items()):
        out.append(
            {
                "kind": "snapshots_unknown",
                "location": loc,
                "what": f"snapshots could not be listed ({why}); check by hand: any taken before "
                "this erasure still hold the person",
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
    for loc, skipped in sorted(run.unscanned.items()):
        for path, why in sorted(skipped.items()):
            out.append(
                {
                    "kind": "not_scanned",
                    "location": loc,
                    "path": path,  # scrubbed like every ID if it names the person
                    "what": f"not read ({why}); may still hold the person",
                }
            )
    if run.nothing_found:
        out.append(
            {
                "kind": "nothing_found",
                "what": "no record matched the identifiers given; nothing was erased. Check "
                "them for typos before confirming the erasure to the person",
            }
        )
    elif not run.complete:
        why = (
            "Verify still failed after the last round"
            if run.rounds and not run.rounds[-1].verification.passed
            else "some records were not scanned (see not_scanned)"
        )
        out.append({"kind": "incomplete", "what": why})
    return out


# The first four are written together: with a gap, "on 20 December …" has the shape of an IBAN.
_IBAN = re.compile(
    rf"(?<![A-Z0-9])[A-Z]{{2}}\d{{2}}(?:{NUMBER_SEP}[A-Z0-9]){{11,30}}", re.IGNORECASE
)
_INTERNATIONAL = re.compile(rf"\+(?:{NUMBER_SEP}\d){{7,}}")
_NATIONAL = re.compile(rf"\(?0(?:{NUMBER_SEP}\d){{6,}}")


def _looks_personal(text: str) -> str | None:
    """What kind of identifier `text` seems to hold, if any (T27). A follow-up has no profile to
    check against, so this goes by shape. A number starting with 0 counts only when it is all
    there is: snapshot names are full of dates and times."""
    if EMAIL_SHAPE.search(text):
        return "an email address"
    text = number_words.to_digits(text)
    if _INTERNATIONAL.search(text) or _NATIONAL.fullmatch(text.strip()):
        return "a phone number"
    for m in _IBAN.finditer(text):
        raw = iban_key(m.group())
        for n in range(15, len(raw) + 1):
            digits = "".join(str(int(ch, 36)) for ch in raw[4:n] + raw[:4])
            if int(digits) % 97 == 1:
                return "an IBAN"
    return None


def followup(
    previous: VerifiedReport, events: Iterable[Mapping[str, str]], operator: str | None = None
) -> Report:
    """A new report for events after `previous` was closed. Its header names the old root."""
    r = start(previous.ticket_id, previous, operator=operator)
    for e in events:
        for value in e.values():
            if kind := _looks_personal(value):
                # Not repeated back: the terminal's log is no better a place for it.
                raise ReportError(
                    f"an event looks like it holds {kind}. Reports are permanent and hold no "
                    "personal data: use an ID (a ticket, a snapshot name, a company)"
                )
        r.add("event", dict(e))
    r.close({"events": len(r.entries) - 1})
    return r


def lifted(ticket_id: str, entries: Sequence[Any], operator: str | None = None) -> Report:
    """The report of a lifted suppression (E16): which entries went, by date and key version.

    Like an erasure it's a closed, hash-chained report under its own ticket, so lifting a block
    is as accountable as adding one. It holds no identifiers: the entries are keyed tokens, and
    only their dates and key versions are written.
    """
    r = start(ticket_id, operator=operator)
    for e in entries:
        r.add(
            "suppression_lifted",
            {"mode": e.mode, "added": e.added, "key_version": e.key_version or "1"},
        )
    r.close({"status": "lifted", "entries": len(entries)})
    return r


def awaiting_review(r: Report) -> int:
    """How many records of a closed erasure report still wait for a human (COMPLIANCE C1)."""
    kinds = ("review_pending", "near_copy_open")
    return sum(
        e["data"].get("count", 0)
        for e in r.entries
        if e["type"] == "gap" and e["data"].get("kind") in kinds
    )


def confirmation(r: Report) -> str:
    """The text to send with the erasure confirmation, to the person and the DPO.
    Only for a confirmable status (COMPLIANCE C1); pending reviews are stated, not hidden."""
    text = (
        f"Erasure report {r.report_id} for request {r.entries[0]['data']['ticket_id']}\n"
        f"Root hash: {r.root}\n\n"
        "Keep this. It identifies the original deletion report: if the report is ever "
        "questioned, this hash shows which version is genuine.\n"
    )
    if r.entries[0]["data"].get("suppressed"):
        text += (
            "\nSo that your data does not come back in later uploads, we keep a one-way coded "
            "token of the identifiers you gave us on a suppression list. It can't be read back "
            "into your details. If you want it removed (for example, if you become a customer "
            "again), contact us and quote the request number above.\n"
        )
    n = awaiting_review(r)
    if n:
        text += (
            f"\n{records(n)} that may mention you still await review by a person. "
            "You will receive a follow-up report with its own root hash once they are decided.\n"
        )
    return text


def records(n: int) -> str:
    return f"{n} record" if n == 1 else f"{n} records"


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


_FIELDS = {"seq", "type", "ts", "data", "prev", "hash"}


def verify_report(path: Path, expected_root: str | None = None) -> VerifiedReport:
    """Check the chain. With `expected_root` (the copy that was sent out), also that this is
    the original, not a consistent rewrite."""
    problems: list[str] = []
    entries = []
    # A malformed file is an invalid report, never a crash (attack report #5).
    try:
        lines = path.read_text(encoding="utf-8").split("\n")  # G16: not splitlines(), as in G5
    except UnicodeDecodeError:
        return VerifiedReport(False, ["not a UTF-8 text file"])
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
            as_written = canonical(e) == line.rstrip("\r")
        except (ValueError, RecursionError):
            problems.append(f"line {i + 1}: not JSON")
            continue
        if not isinstance(e, dict) or not isinstance(e.get("data", {}), dict):
            problems.append(f"line {i + 1}: not a report entry")
            continue
        if not as_written or e.keys() != _FIELDS:
            # A18: the hash covers what the fields say, not what else is on the line. A repeated
            # field shows a reader one value and the hash another.
            problems.append(f"line {i + 1}: fields added, missing, repeated or rewritten")
        entries.append(e)
    if not entries:
        return VerifiedReport(False, ["empty report"])
    prev = GENESIS
    for i, e in enumerate(entries):
        if e.get("seq") != i:
            problems.append(f"entry {i}: seq {e.get('seq')} out of order")
        if e.get("prev") != prev:
            problems.append(f"entry {i}: does not link to the entry before it")
        try:
            want = entry_hash(
                e.get("prev", ""), e.get("seq"), e.get("type"), e.get("ts"), e.get("data")
            )
        except (TypeError, UnicodeEncodeError):  # no report this tool wrote has such a value
            want = None
        if want is None or e.get("hash") != want:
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
    """Refuse a report that contains any of the person's identifiers, in any field.

    Except what the tool made up itself (A12): a customer ID like "2026" is part of many a date or
    random ID, and refusing then loses the report of an erasure that did happen.
    """
    text = "\n".join(_given_texts([e["data"] for e in entries]))
    if find_in_text(text, profile) or has_strong(text, profile):
        raise ReportError("the report would contain the person's identifiers; not written")


# ---- helpers ------------------------------------------------------------------------------

_MADE_BY_THE_TOOL = {
    "content_hash",
    "content_key_id",
    "finishes_incomplete_report",
    "format",
    "point_id",  # another tool's point ID is scrubbed before it gets here
    "previous_report_id",
    "previous_root",
    "report_id",
    "request_received",
    "started",
    "tool",
}


def _given_texts(value: Any) -> Iterator[str]:
    """Every text in the report that came from outside: IDs, paths, names, messages."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for k, v in value.items():
            if k not in _MADE_BY_THE_TOOL:
                yield from _given_texts(v)
    elif isinstance(value, list):
        for v in value:
            yield from _given_texts(v)


def names_in_id(value: str, profile: Profile) -> bool:
    """Is the person's name in this ID or file name, where words aren't separated as in a text
    (A11)? "fred_hernandez.txt", "FredHernandez2024.txt", "hernandez-f.txt"."""
    words = re.sub(r"(?<=[^\W\d_A-Z])(?=[A-Z])|[\W\d_]+", " ", value)
    if any(m.variant.strength == "weak" for m in find_in_text(words, profile, fuzzy=False)):
        return True
    letters = name_key(words).replace(" ", "")
    full = [v for v in profile.weak_variants if v.rule.split("+")[0] in ("given", "reversed")]
    return any(v.key.replace(" ", "") in letters for v in full)


class _Scrubber:
    """Replace any ID that contains one of the person's identifiers by a keyed hash."""

    def __init__(
        self,
        profile: Profile,
        key: bytes | None,
        point_ids: Mapping[str, str],
        cited_ids: Mapping[tuple[str, str], str],
    ) -> None:
        self.profile = profile
        self.point_ids = point_ids  # G14: of points this tool didn't create
        self.cited_ids = cited_ids  # A7: of records whose ID the data repeats
        self.key = key or os.urandom(32)  # without a key: unlinkable, still unique per run
        self.replaced = 0

    def __call__(self, value: str, what: str) -> str:
        if not (
            find_in_text(value, self.profile)
            or has_strong(value, self.profile)
            or names_in_id(value, self.profile)
        ):
            return value
        self.replaced += 1
        data = f"{what}\x00{value}".encode("utf-8", "surrogatepass")
        digest = hmac.new(self.key, data, hashlib.sha256).hexdigest()
        return f"id-hmac:{digest[:32]}"

    def location(self, location: str, chunk_id: str, vectors_location: str) -> dict[str, str]:
        written = self.cited_ids.get((location, chunk_id), chunk_id)
        scrubbed = self(written, "chunk_id")
        out = {"location": self(location, "location"), "chunk_id": scrubbed}
        # The point ID is uuid5(public namespace, chunk_id): no text survives, but anyone who
        # guesses the chunk ID can recompute it. So it is written only when the chunk ID itself
        # could be written: for a scrubbed ID it would be a hash of the identifier (attack
        # report #2, 2026-12-08). The keyed chunk_id hash already lets the company find it.
        if location == vectors_location and scrubbed == written:
            foreign = self.point_ids.get(chunk_id)
            out["point_id"] = self(foreign, "point_id") if foreign else point_id(chunk_id)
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
