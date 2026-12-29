# Erasure Proof

Erase one person from a RAG system, check that nothing about them can still be retrieved,
and write a deletion report that proves it without naming them.

A GDPR Art. 17 request ("delete everything you hold about me") is hard for a RAG system: the
person is in the vector database, the source files it was built from, the query log, the answer
cache, the database's own write-ahead log and its snapshots. A delete by customer ID misses most
of it; a keyword delete also removes their namesakes. Erasure Proof finds every trace, erases
what is theirs, redacts what only mentions them, attacks the result to check it, and writes a
tamper-evident report. Qdrant is the first supported database. Every design choice, with its
numbers and the alternatives, is in [DECISIONS.md](DECISIONS.md).

![Ask about Fred, erase him, ask again, then check the deletion report against its root hash](docs/demo.gif)

Real output for an invented company, with only the waiting cut. Fred's phone is found although a
colleague wrote it in words, and his IBAN although it has slashes. `_fred.hernandez@…` could be
him or somebody else, so the tool asks before anything is erased (026). Afterwards the same
question shows none of his details, and the other customers' records are untouched.
Re-record it with `uv run --group demo python docs/demo/make_demo.py` (it needs a Qdrant binary,
in `DEMO_QDRANT`).

## Results (2,000 synthetic documents, 50 erasure requests, every store)

Measured against the generator's ground truth, never against the tool's own checks (006).

| Strategy | Still there, all four stores | Vector DB | Source files | Query log | Answer cache |
|---|---|---|---|---|---|
| Naive: delete by owner ID | 89% | 57% | 100% | 75% | 100% |
| Keyword: also exact name or email | 55% | 30% | 30% | 38% | 77% |
| Erasure Proof, on its own | 17% | 29% | 29% | 56% | 0% |
| Erasure Proof + human review (~6 records per request) | **1%** | 3% | 3% | 0% | 0% |

- **Keyword deletes namesakes:** 31 of 33 records of other people with the same name were
  deleted. Erasure Proof touched none outside the answer cache, where dropping an entry only
  costs a cache miss (013.1).
- **"On its own" leaves name-only mentions for a human on purpose:** "Mr. Hernandez called"
  could be someone else (009). The review row assumes a perfect reviewer, so it is a best case.
- **Long documents:** split into chunks, a ticket's name-only paragraph loses the email that
  identified it. Treating the document as one unit took leaks there from 71 of 150 probe
  queries to 0, with no namesake or relative touched (019).

## How it works

```
Find     every store: owner tags, every spelling of name/email/phone/IBAN/customer ID,
         typos, provenance of cached answers. "high" needs a strong identifier in the same
         document; a name alone goes to review.                          (008, 009, 011, 013, 019)
Erase    owned documents: delete everywhere. Mentions: redact the span, re-embed.
         Near-copies of an owned document: redacted, and a human is asked
         "delete the whole document?".                                            (014, 016)
Verify   attack the result: Find again, the old vectors as queries, the questions a user
         would ask, and an independent name check with spaCy. Up to 3 rounds.   (015, 012)
Compact  rewrite the segments, so deleted points leave the disk, not only the index.  (017)
Suppress add the person to a keyed-hash list; every later upload is screened.         (018)
Report   a hash-chained report with no identifiers; its root goes to the person.      (005)
```

## Quick start

```bash
uv sync
docker compose up -d                      # Qdrant v1.20.2, storage on disk in data/qdrant
uv run erasure-proof doctor               # checks Qdrant, keys, Ollama, spaCy; prints the fix for each

# A synthetic fake company (no real personal data), then a small RAG over it
uv run python -m benchmark generate
uv run erasure-proof index
uv run erasure-proof ask "What do we know about <a name from data/dataset/people.json>?"
uv run erasure-proof ask "..." --no-answer     # retrieval only; answers need Ollama + llama3.1:8b

# Find every trace (read-only; matched text hidden unless --show-matches)
uv run erasure-proof find --first-name Fred --last-name Hernandez \
    --email fred.hernandez@example.net --customer-id P01 --gender m

# Erase: a dry run first, then --apply with the company's request ticket ID
uv run erasure-proof erase --first-name Fred --last-name Hernandez \
    --email fred.hernandez@example.net --customer-id P01 --gender m
export ERASURE_PROOF_CONTENT_KEY=<64 hex chars from your secret store>
uv run erasure-proof erase ... --apply --ticket DSR-2026-0042   # shows the plan, asks [y/N]

# Check a report, and that it is the original (the root that was sent out)
uv run erasure-proof verify-report data/runtime/reports/<id>.jsonl --root <root hash>

# After restoring a Qdrant snapshot: re-apply every erasure (dry run, then --apply)
uv run erasure-proof rescreen
```

Useful `erase` options:

| Option | What it does |
|---|---|
| `--gender f\|m` | From the CRM. Never narrows the search; keeps an other-gender salutation ("Mrs. Hernandez" in Fred's ticket, likely a relative) for review (008). |
| `--sources DIR` | Also search and erase the source files the index was built from. |
| `--answers` | Verify also checks generated answers (Ollama, about 25 s more per request). Off by default (015.3). |
| `--names` | Verify's independent name check with spaCy (`uv sync --group ner`). 0 false alarms on the benchmark, and it caught 5 mentions Find missed (012). |
| `--no-suppress` | Don't add the person to the suppression list. |
| `--max-share` | Refuse `--apply` if the plan touches more than this share of any one store (the documents, the cache, the query log or a source folder; default 0.2, and more than 10 records). A blank or junk identifier would match everything (021, B2). |
| `--person FILE` | Read the identifiers from a JSON file, or `-` for stdin: `{"last_name": "…", "emails": ["…"], "customer_ids": ["…"]}`. Options stay in your shell history, after the person is erased everywhere else. In a terminal, give no identifier at all to be asked |
| `--yes` | Don't ask before erasing. Only a terminal is ever asked: scripts and CI never are (020). |
| `--received YYYY-MM-DD` | When the request arrived. The report records it and the days used (GDPR Art. 12(3): one month, extendable by two more if the person is told within the first). |
| `--operator` | Who ran it, for the report. Default: your login name @ this computer (`ERASURE_PROOF_OPERATOR`). |

If nothing matches the identifiers, the run stops with **"Search completed: nothing found."**
That's usually a typo. A terminal is asked whether to write a "nothing found" report anyway;
a script needs `--yes`. A phone given without its area code is accepted with a warning: it
can't match a number written with one.

## The deletion report

One JSON object per line, each entry's SHA-256 hash covering the previous one. It stores the
company's ticket ID, locations (collection, point ID, chunk), the match types and decisions,
every probe with its threshold and result, and every gap the tool can't close. It never stores
a name, email, customer ID, chunk text or the verification queries, and **no hashes of
identifiers**: a hash the company can match back to the person is still personal data, and
emails are easy to guess. Before writing, every ID is screened against the person and the
whole report is scanned; a report that would contain an identifier is refused.

**It is still personal data to you.** Your ticket ID links the report to the person, and
`operator` is an employee's login. So inside the company the report is *pseudonymous*
personal data (GDPR Recital 26), not anonymous: keep it under access control like the ticket.

The report's `status` says what you may tell the person (COMPLIANCE C1):

| Status | Meaning | Confirmation |
|---|---|---|
| `complete` | Verify passed, nothing left for a human | Written; send it |
| `complete_pending_review` | Verify passed, but name-only records or near-copy questions wait for a human | Written, **and it says how many records await review**; record the decisions with `followup` |
| `incomplete` | Verify failed, or a file or folder couldn't be read | **Not written.** Fix what the report lists and re-run with the same ticket and identifiers; the new report says which one it finishes |
| `nothing_found` | The identifiers matched nothing (usually a typo) | **Not written** |

If the person was added to the suppression list, the confirmation also tells them so: a
one-way coded token is kept so their data doesn't come back, and how to have it removed
(GDPR Art. 12–14). The report header records it (`suppressed`).

- **Send the root hash with the erasure confirmation**, to the person and the DPO. The chain
  alone only proves the file is consistent: whoever can edit it can recompute every hash. Their
  copy of the root proves which report is the original. `erase` writes the text to send next
  to the report (`<id>.confirmation.txt`).
- **A report is closed once its root is sent.** Later events go into a follow-up report that
  starts with the previous root: `erasure-proof followup <report> --event snapshot_deleted=<name>`.
- **Content hashes** are HMAC-SHA256 of each deleted or redacted record's text, keyed with
  `ERASURE_PROOF_CONTENT_KEY`. They are evidence and catch exact copies; re-uploads are blocked
  by the suppression gate, not by hashes. **If the content key is lost**, old reports stay
  valid (the chain still checks), but their content hashes can no longer be matched.

**Example:** [docs/example-report.jsonl](docs/example-report.jsonl) is one real run on the
synthetic dataset (one person, all four stores, no reviewer): 27 actions, 3 probes, 8 gaps,
including 11 name-only records left for review, so its status is `complete_pending_review`
and its confirmation says 12 records (with one open near-copy question) await review. It verifies with the root in
[docs/example-report.confirmation.txt](docs/example-report.confirmation.txt). One action entry:

```json
{"seq": 1, "type": "action", "ts": "2026-12-10T12:31:54+00:00",
 "data": {"round": 1, "location": "qdrant:benchmark", "chunk_id": "doc-1683#0",
          "point_id": "16fea215-8b13-5265-965b-8b02b5a91963",
          "action": "delete", "reason": "person owns the document",
          "matches": [{"source": "content", "kind": "email", "rule": "given", "confidence": "high"},
                      {"source": "metadata", "kind": "customer_id", "rule": "owner_tag", "confidence": "high"}, "..."],
          "content_hash": "494b634b…"},
 "prev": "71adf890…", "hash": "41bf0ab4…"}
```

The example's content hashes use a public demo key (`benchmark example-report`), never a real one.

## Running it for real: what you need to know

- **Protect Qdrant.** A Qdrant anyone on the network can reach lets them read every document,
  or put an erased person back after the report is closed. Enable an API key in Qdrant and set
  `QDRANT_API_KEY`; the tool sends it on every request. It's read from the environment only, not
  a flag, so it doesn't end up in shell history. Use an `https://` URL for any Qdrant that isn't
  on this machine. `erasure-proof doctor` warns about a remote Qdrant with no key, or a key over
  plain http.
- **Keys must be long.** `ERASURE_PROOF_CONTENT_KEY` must be at least 32 bytes (64 hex
  characters); a shorter one is refused (T7).
- **The embedding model is pinned** to the revision the benchmarks were measured with (T9). Set
  `HF_HUB_OFFLINE=1` in production, so the model comes from the local cache and nothing is
  downloaded at erasure time.
- **Personal data stays out of logs.** `find --show-matches` is refused when the output isn't a
  terminal (a pipe, a file, CI) unless you add `--force`. In that case the person's identifiers
  in the names of unscanned files are shown as `[...]` (T11).
- **Back up the keys with the list.** A lost suppression key leaves its entries unmatchable,
  and a lost content key leaves old reports' hashes unlinkable. Keep both in the secret store
  and its backups.
- **Exit codes.** `erase` exits 1 when it stopped before changing anything (fix the cause,
  re-run). It exits 2 when it stopped partway, or when the report file couldn't be written:
  re-run the same command with the same ticket to finish, and its report says it resumed.
- **A dropped connection is retried.** Every Qdrant call the tool makes is safe to repeat, so a
  lost connection, a timeout or a busy server (429, 502, 503, 504) is retried up to 3 times,
  waiting about 0.5 s then 1 s. If Qdrant stays down, the run stops; re-run it to finish
  (the journal records the interruption).
- **A Qdrant delete doesn't remove data from disk.** Points are only marked deleted until the
  segment is vacuumed. The tool compacts every collection it changed after each erasure (017).
- **If an erasure is killed during compaction**, the collection keeps the lowered vacuum
  settings, so every write vacuums. `doctor` warns and prints the fix; the next erasure puts
  Qdrant's defaults back. If compaction or the snapshot listing fails, the report lists it as a
  gap instead of the run crashing.
- **The write-ahead log keeps the original writes** until about `wal_capacity_mb` (32 MB by
  default) of later writes rotate it out. Set a small `wal_capacity_mb` on collections that
  hold personal data, so this happens quickly. The report lists it as a gap.
- **Snapshots are copies no delete touches.** The tool lists them and never deletes them:
  backups are the operator's call, and some are kept for legal reasons. The report names them.
- **After restoring a snapshot or backup, run `erasure-proof rescreen`.** A restore skips the
  upload gate and brings every erased person in it back. `rescreen` applies the suppression
  list to the whole collection (a dry run first, then `--apply`) and drops the cached answers
  built from what it removes. You record it in the
  erasure's report with `followup --event snapshot_restored=<name>` (COMPLIANCE C2).
- **The suppression list is pseudonymous personal data.** It exists only so the erasure is
  honoured when the person's data is uploaded again, and holds the minimum for that: keyed
  HMAC tokens of their identifiers and an optional f/m. Keep its key in your secret store
  (`ERASURE_PROOF_SUPPRESSION_KEYS="1:<hex>,2:<hex>"`), separate from the content key. It
  can't be rotated the usual way, because the identifiers are gone and can't be re-hashed:
  `erasure-proof rotate-suppression-key` starts a new version for new entries and keeps the old
  ones for matching. **A lost suppression key means its entries can no longer be matched.**
- **The key file must be private.** Without the environment variable, the key lives in a file
  next to the list (`<list>.key`), created mode 600. On Linux and macOS, a key file other users
  can read is refused, because key plus list answers "was this person erased?". Key files made
  by v0.1.0 got the default mode: run `chmod 600 <list>.key` once after upgrading.
- **Lifting a suppression.** If an erased person comes back (a new contract), their new
  documents stay blocked until the block is lifted:
  `erasure-proof lift-suppression --email <their email> --ticket <ticket>`. Every entry sharing
  one of the given identifiers goes; a name alone is refused. It writes its own report.
- **A similar email is a question, never a guess.** `_george@example.net` can be George's address
  in italics or another person's. In a terminal, `erase --apply` shows both addresses and asks
  yes or no before anything is erased (Enter means no), and the report records the answer without
  the address. A script isn't asked: the email stays and waits for review. George's phone, IBAN or
  customer ID in the same record settles it as his; his usual email there doesn't.
- **The person is suppressed before anything is erased.** If a run dies halfway, they're
  suppressed but not fully erased, so the next `index` can't bring them back. Re-run the same
  `erase` to finish; it won't add them twice.
- **An interrupted run is recorded.** From the first change until its report is written, a run
  keeps a journal in the report folder (`<hash of the ticket>.inprogress`: ticket, start time,
  operator, and keyed tokens of the identifiers, which nobody can read without the key). If the
  run dies or ends `incomplete`, the journal stays, and only a request with all the same
  identifiers can finish it (you may add more). Re-running with the same
  ticket finishes the job, and its report's header says which run it resumed
  (`resumes_interrupted_run`). A leftover `.inprogress` file means a run with no report.
  If the interrupted run had already erased something and the re-run finds nothing left, the
  report closes as complete (once Verify passes), not "nothing found". If it died before
  changing anything, "nothing found" is still treated as a possible typo. Without any key
  (`--no-suppress` and no content key) nobody can tell whose run it was, so that ticket can't be
  finished: use a new one, which erases what is left.
- **Point `--sources` at the RAG's copies, never at your system of record.** `--sources`
  redacts the files themselves. Invoices, contracts and other records a law says you must keep
  (GDPR Art. 17(3)(b); in Germany, for example, HGB §257 and AO §147) must not be altered.
  Erase them from the RAG and keep the original where it is. Exempting such records inside
  the tool is planned for v0.2 (COMPLIANCE C3).
- **How long to keep what the tool writes** (GDPR Art. 5(1)(e)). Reports and confirmations:
  as long as you may have to prove the erasure, typically your limitation period for claims.
  Suppression entries: until lifted, reviewed every few years. A leftover `.inprogress`
  journal: until that run is finished or explained, then delete it (COMPLIANCE C6).
- **Tell the recipients.** GDPR Art. 19 says to tell everyone you passed the data to. Record
  each with `followup --event recipient_notified=<organisation>` (COMPLIANCE C8).
- **The operator is personal data too.** Each report holds the operator's login. Tell your
  staff, or pass a role with `--operator` (COMPLIANCE C9).
- **Upload whole documents in one call.** The gate links a name to the email in the same
  document only within one upload (019).
- **The tool holds no keys and phones home to nobody.** Embeddings and answers run locally.

## Limits

- Only Qdrant so far, and only the stores you give the tool. Backups, exports and other
  systems are listed in the report as not searched.
- Name-only mentions need a human: 314 review records over 50 requests on the benchmark.
- A paragraph with no identifier at all ("She was charged twice") in an untagged document is
  de-linked by redacting the header, not deleted (019).
- Freed blocks in the filesystem or SSD are out of scope, as for any database.
- The tool doesn't decide **who** may run an erasure or **whether** a request is genuine.
  Anyone with CLI and Qdrant access can erase anyone, and checking the requester's identity
  is the company's request process. The `--ticket` links the report to that check. The
  report's `operator` is what the computer says (or `--operator`), not a verified identity.
- The root hash proves which report is the original only once it has been sent. Until then,
  an insider could replace the report with a consistent fake. Timestamping the root
  (OpenTimestamps) is planned for v0.2.
- Source folders: text formats only (`.txt .md .csv .json .html .eml …`), up to 20 MB a file,
  read as UTF-8, or UTF-16/32 with a byte order mark, else Windows-1252, else Latin-1, and
  written back in the same encoding (B3). A file in an encoding it can't tell is listed too.
  A PDF, Word file, symlink or larger file is listed in the report as not scanned, and the run
  is marked incomplete (021, T14).
- The answers probe asks an LLM, and a planted document can tell it not to repeat contact
  details (prompt injection, T8). It is never the only check: the identifier, similarity and
  names probes read the stored records themselves, so a fooled LLM can't pass a store that
  still holds the person.
- Look-alike letters from Cyrillic and Greek ("frеd@" with a Cyrillic е) are matched as the
  Latin ones (T10). Letters from other scripts, text in images and deliberately mangled
  spellings can still get past Find and the re-upload gate.
- A national phone number (`0151 …`) is read as German. Numbers given in international form
  (`+44 …`) are matched in their own country's format.
- The query log is rewritten under a lock (`<log>.lock`). A program that appends without
  taking it is covered too, except for a write in the instant before the file is swapped.
- Answers the RAG already gave to other users can't be taken back (GDPR Art. 17(2)).
- Card numbers (PCI) and health data aren't identifier kinds: the tool doesn't search for them.
- The dataset is synthetic: Faker names, templates, and a 4B model paraphrasing the prose.
  Real documents will be messier, especially German ones.

- **A shared document ID is not proof of ownership.** If another owner uses the same `doc_id`,
  their records stay, and untagged ones go to review instead of being deleted.
- **Don't run Qdrant's Windows build in production.** It can't remove old segment files, so
  erased text stays on disk whatever the tool does. Use Docker or Linux.
- **Payload fields are searched, IDs aren't.** Every string and whole number in a record's
  payload is searched and redacted like its text. An identifier inside a document ID, a field
  name or a decimal number isn't.

## Benchmarks

```bash
uv run python -m benchmark baseline      # vector DB: naive vs keyword vs tool
uv run python -m benchmark side-erase    # all four stores (the table above)
uv run python -m benchmark find          # Find recall and precision
uv run python -m benchmark long-docs     # long documents, spreading by document (019)
uv run python -m benchmark physical      # does a delete leave the disk? (needs Docker)
uv run python -m benchmark reingest      # re-uploads after erasure, per gate (018)
uv run python -m benchmark names         # Verify's spaCy name check (needs --group ner)
uv run python -m benchmark example-report  # regenerate docs/example-report.jsonl
uv run pytest
```

The end-to-end tests run the real command against a real Qdrant: a whole request, a run killed
at each step and started again, a search of Qdrant's files for the erased text, a restored
snapshot, two commands at once, answers typed at a terminal, and the exact wording people read.
A nightly job repeats a request with the real embedding model and a language model. They need a
[Qdrant program](https://github.com/qdrant/qdrant/releases/tag/v1.20.2) and start their own
server in a temporary folder. CI runs them on every push; without the program they are skipped.

```bash
E2E_QDRANT=/path/to/qdrant uv run pytest tests/e2e      # about 10 minutes
```

## Licence

MIT, see [LICENSE](LICENSE).
