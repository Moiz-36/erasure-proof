# Compliance review: does Erasure Proof do what GDPR Art. 17 needs, and does the README claim more?

Run 2026-12-10 with the `compliance-review` skill, on commit `e57a026` (343 tests, CI green).
Read: README.md, DECISIONS.md, `report.py`, `pipeline.py`, `cli.py`, `suppress.py`, `verify/`.
This is an engineering review against the regulation's text, **not legal advice**.

IDs C1–C11. Same rule as [FINDINGS.md](FINDINGS.md): each one gets a failing test first, or a
decision in DECISIONS.md, before it's closed.

---

## Which regulations apply

| Regulation | Applies? | What it asks of an erasure tool | Status |
|---|---|---|---|
| **GDPR** (EU/EEA) | **Yes, the target** | Art. 17 erasure; Art. 12(3) deadline; Art. 17(3) exceptions; Art. 19 tell recipients; Art. 5(2) prove it; Art. 13/14 transparency; Art. 32 security | Mostly met; gaps C1–C8 |
| German retention law (HGB §257, AO §147) | Yes, if the RAG holds business records (the dataset is German/English) | Some records **must not** be deleted for years | **Gap C3** |
| CCPA/CPRA (California) | Not claimed | §1798.105 delete; 45-day deadline; tell service providers | Not claimed in README; fine as is (C11) |
| HIPAA | No | Health data isn't an identifier kind | N/A |
| PCI-DSS | No | Card numbers aren't an identifier kind (IBAN is) | N/A; see C11 |
| SOC 2 | No | | N/A |

---

## Where the person's data lives, and what the tool does with it

```
[Person's request] → company ticket (outside the tool: identity check, Art. 12(6))
        ↓ identifiers typed by the operator (name, email, phone, IBAN, customer ID, f/m)
[erasure-proof find/erase] ──→ Qdrant (points, WAL, snapshots) ── delete / redact / compact
        │                  ──→ source files (--sources)             ── delete / redact   ← C3
        │                  ──→ query log, answer cache              ── drop / rewrite
        │                  ──→ local LLM + embedder (no third party) ── Verify probes only
        ↓
[report.jsonl]  ticket ID, operator, locations, keyed content hashes  ← C4 (still personal data)
[confirmation.txt] root hash → person + DPO                            ← C1, C5
[suppression list] keyed HMAC tokens + optional f/m, kept on purpose   ← C5, C6
[.inprogress journal] ticket hash, start time, operator; deleted when the report is written
```

| Data | Basis for keeping it | How long | Who receives it |
|---|---|---|---|
| The person's records in RAG stores | None any more: that's the erasure | Until erased | — |
| Report (ticket ID, operator, locations, hashes) | Art. 6(1)(c) + Art. 5(2): proving the erasure | **Not stated (C6)** | DPO; root hash to the person |
| Suppression list (HMAC tokens, f/m) | Art. 6(1)(c)/(f): honouring the erasure | **Not stated (C6)** | Nobody |
| Operator (`login@host`) | Art. 6(1)(c)/(f): accountability | As the report | DPO |
| Snapshots, backups, WAL | Company's backup policy | Company's policy | Listed as gaps; **C2** |

The tool sends nothing to a third party: embeddings and answers run locally, and the model is
pinned and can run offline (T9). Verify's probe queries aren't written to the query log.
**There is no sub-processor to cover with a contract.**

---

## What it already does right (no action)

- **Finds every copy, not only the main one:** vector DB, source files, query log, answer cache,
  WAL and snapshots. Art. 17 covers all of them, and most tools stop at the first.
- **Keeps namesakes:** keyword deletion erased 31 of 33 records of other people. That would be
  an Art. 5(1)(d)/Art. 32 incident in its own right. The tool touched none.
- **A real delete:** compaction after each erasure (017). A Qdrant delete only marks points
  deleted.
- **Lists what it couldn't reach** in every report (WAL, snapshots, unscanned files, other
  systems). That's honest, and matches regulators' guidance that backups only need to be
  "put beyond use".
- **Minimal report:** no identifiers, no identifier hashes (005).
- **Identity check is out of scope**, and the README says so (Art. 12(6)).
- **Security:** API key, private key files, retries, atomic writes (T1, T5, F1, F8).

---

## Gaps

| ID | Area | GDPR | What happens now | Gap | Severity | Fix |
|---|---|---|---|---|---|---|
| **C1** | Claim to the person | Art. 17(1), 12(3), 5(1)(a) | `Run.complete` (`pipeline.py:79`) needs only Verify passing, all files scanned and something found. **Name-only records left for review (`review_pending`) and unanswered near-copy questions don't stop "complete"**, and the CLI then says "Send the root hash … The report is now closed." (`cli.py:690`). It prints that **whatever the status**, even for an `incomplete` run. On the benchmark that's about 6 records per request, and 17% of people still have data left without a reviewer. | A confirmation can be sent while records that may be the person are still there. | **Mandatory** | **Decision needed:** a status such as `complete_pending_review` that the CLI won't call closed; or `complete` requires zero pending reviews and zero open questions; or keep it, and the confirmation text says "N records await review". Then a test. |
| **C2** | Backups | Art. 17(1); regulators' "beyond use" guidance | Snapshots are listed and never deleted (right). But **restoring one brings the person back with no screening**: the suppression gate only runs on `index`. | Erased people come back after a restore, silently. | **Strongly recommended** | A `rescreen` command that runs the suppression list over a collection and erases matches, plus a README line: "after restoring a snapshot, run `rescreen`". |
| **C3** | Records the law says to keep | Art. 17(3)(b), (e) | Nothing exempts a record. `--sources` **redacts the source files themselves**, so an invoice or contract (kept for years under HGB §257 / AO §147) can be altered. | The tool can break a retention law while honouring Art. 17. | **Strongly recommended** | **Decision needed:** an exclusion rule (path pattern or doc type) with a reason. Excluded records are taken out of RAG retrieval but kept at the source, and the report logs them as `retained` with the legal basis (Art. 18 restriction). At minimum, a README warning: point `--sources` at RAG copies, never at the system of record. |
| **C4** | README overclaim | Art. 4(1), 4(5), Recital 26 | README: "a hash-chained report **with no personal data**" and "proves it **without containing them**". The ticket ID links the report to the person inside the company, and the operator field is the employee's login. | To the company, the report is **pseudonymous personal data**, not anonymous. An interviewer or DPO will catch this. | **Strongly recommended** | Reword: "no names, emails or other identifiers; linked to the person only through your ticket ID, so treat it as pseudonymous personal data". Doc-only. |
| **C5** | Telling the person | Art. 12(1), 13/14, 19 (last sentence) | `confirmation()` (`report.py:546`) gives the report ID, ticket and root hash. It doesn't say the person is **kept on a suppression list**, why, or how it's lifted. | Processing that continues (the suppression list) isn't disclosed to the person. | **Strongly recommended** | One paragraph in the confirmation text: "To stop your data coming back, we keep a one-way coded token of your identifiers. It can't be read back. Contact us to remove it." Test-first. |
| **C6** | Storage limits | Art. 5(1)(e) | No retention period is suggested for reports, the suppression list, confirmation files or leftover `.inprogress` journals. | Those copies are kept indefinitely by default. | **Advisory** | README: reports for as long as claims are possible (the company's limitation period); suppression entries until lifted, or reviewed every N years; journals deleted once a run is resolved. `doctor` could flag `.inprogress` files older than X days. |
| **C7** | Deadline wording | Art. 12(3) | README: "GDPR gives one month". The report counts days used. | Incomplete: the deadline can be extended by two further months, if the person is told within the first month. | **Advisory** | Fix the README line. Optionally `--extended` in the report (no "late" gap, as E27 decided). |
| **C8** | Telling recipients | Art. 19, 17(2) | Nothing records which recipients were told about the erasure. RAG answers already shown to other users can't be recalled. | No evidence of the Art. 19 step. | **Advisory** | Document `followup --event recipient_notified=<org>` (check that free-form events work), and a Limits line: answers already given can't be taken back. |
| **C9** | Operator is a person too | Art. 13 (employees), 88 | `getuser()@host` goes into every report (T2). | Staff should know their login is recorded. | **Advisory** | A README line. `--operator` already allows a role name. |
| **C10** | Remaining text after redaction | Recital 26 | Already in Limits (019): "She was charged twice" stays, de-linked. | Accepted; it's documented. | — | None. Keep the line. |
| **C11** | Scope claims | — | GDPR only; CCPA not claimed. Card numbers aren't an identifier kind. | None as long as the README doesn't claim more. | **Advisory** | Optional Limits line: "Card numbers (PCI) aren't searched for." |

## Severity key
- **Mandatory:** the tool or README states something to the person that may not be true. Fix before anyone relies on it.
- **Strongly recommended:** a real-deployment risk. Fix in v0.1.x.
- **Advisory:** wording or docs. Schedule it.

## Decisions needed (decided 2026-12-10: Claude's recommendation on all three, see DECISIONS.md 023)

| ID | Question | Claude's recommendation |
|---|---|---|
| C1 | What may the confirmation say while reviews are pending? | A third status, `complete_pending_review`. The CLI doesn't say "closed", and the confirmation lists the count. Reviews then go into a follow-up report. Honest, and it keeps today's flow. |
| C3 | Legal retention: build exclusions now, or warn only? | v0.1.x: the README warning plus a refusal when `--sources` points at a folder marked "system of record" is probably overkill. **Warn now; build exclusions (Art. 18 restrict) in v0.2.** |
| C2 | `rescreen` now or v0.2? | Now. It reuses the suppression gate and Find, about half a day. |

## Not covered
Art. 15 (access) and Art. 20 (portability). The tool's `find` could support access requests,
but nothing claims it. No DPIA: the tool isn't high-risk processing in its own right.

---

## Status (2026-12-10)

| ID | Status |
|---|---|
| C1 | **Fixed** (`test_C1_*`): `complete_pending_review` status; count in the confirmation; no confirmation for `incomplete`/`nothing_found` |
| C2 | **Fixed** (`test_C2_*`): `erasure-proof rescreen` |
| C3 | README warning now; exemptions in v0.2 (user's decision, 023) |
| C4 | **Fixed** (README wording) |
| C5 | **Fixed** (`test_C5_*`): `suppressed` in the header, a paragraph in the confirmation |
| C6, C7, C9, C11 | **Fixed** (README) |
| C8 | **Fixed** (`test_C8_*`: `followup` already records it; README documents it) |
| C10 | Accepted (already in Limits) |
