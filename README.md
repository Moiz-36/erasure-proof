# Erasure Proof

Erase one person from a RAG system, check that nothing about them can still be retrieved,
and write a deletion report that proves it without containing them.

A GDPR Art. 17 request ("delete everything you hold about me") is hard for a RAG system: the
person is in the vector database, the source files it was built from, the query log, the answer
cache, the database's own write-ahead log and its snapshots. A delete by customer ID misses most
of it; a keyword delete also removes their namesakes. Erasure Proof finds every trace, erases
what is theirs, redacts what only mentions them, attacks the result to check it, and writes a
tamper-evident report. Qdrant is the first supported database. Every design choice, with its
numbers and the alternatives, is in [DECISIONS.md](DECISIONS.md).

![Find, erase and verify one person, then check the deletion report against its root hash](docs/demo.gif)

Real output on the synthetic dataset, with only the waiting cut. The WARN lines are hits
Verify hands to a human instead of erasing them, such as name-only mentions (009).
Re-record it with `uv run --group demo python docs/demo/make_demo.py`.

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
Report   a hash-chained report with no personal data; its root goes to the person.    (005)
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
```

Useful `erase` options:

| Option | What it does |
|---|---|
| `--gender f\|m` | From the CRM. Never narrows the search; keeps an other-gender salutation ("Mrs. Hernandez" in Fred's ticket, likely a relative) for review (008). |
| `--sources DIR` | Also search and erase the source files the index was built from. |
| `--answers` | Verify also checks generated answers (Ollama, about 25 s more per request). Off by default (015.3). |
| `--names` | Verify's independent name check with spaCy (`uv sync --group ner`). 0 false alarms on the benchmark, and it caught 5 mentions Find missed (012). |
| `--no-suppress` | Don't add the person to the suppression list. |
| `--yes` | Don't ask before erasing. Only a terminal is ever asked: scripts and CI never are (020). |

## The deletion report

One JSON object per line, each entry's SHA-256 hash covering the previous one. It stores the
company's ticket ID, locations (collection, point ID, chunk), the match types and decisions,
every probe with its threshold and result, and every gap the tool can't close. It never stores
a name, email, customer ID, chunk text or the verification queries, and **no hashes of
identifiers**: a hash the company can match back to the person is still personal data, and
emails are easy to guess. Before writing, every ID is screened against the person and the
whole report is scanned; a report that would contain an identifier is refused.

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
including 11 name-only records left for review. It verifies with the root in
[docs/example-report.confirmation.txt](docs/example-report.confirmation.txt). One action entry:

```json
{"seq": 1, "type": "action", "ts": "2026-12-01T14:51:47+00:00",
 "data": {"round": 1, "location": "qdrant:benchmark", "chunk_id": "doc-1683#0",
          "point_id": "16fea215-8b13-5265-965b-8b02b5a91963",
          "action": "delete", "reason": "person owns the document",
          "matches": [{"source": "content", "kind": "email", "rule": "given", "confidence": "high"},
                      {"source": "metadata", "kind": "customer_id", "rule": "owner_tag", "confidence": "high"}, "..."],
          "content_hash": "494b634b…"},
 "prev": "a52cad80…", "hash": "44bde810…"}
```

The example's content hashes use a public demo key (`benchmark example-report`), never a real one.

## Running it for real: what you need to know

- **A Qdrant delete doesn't remove data from disk.** Points are only marked deleted until the
  segment is vacuumed. The tool compacts every collection it changed after each erasure (017).
- **The write-ahead log keeps the original writes** until about `wal_capacity_mb` (32 MB by
  default) of later writes rotate it out. Set a small `wal_capacity_mb` on collections that
  hold personal data, so this happens quickly. The report lists it as a gap.
- **Snapshots are copies no delete touches.** The tool lists them and never deletes them:
  backups are the operator's call, and some are kept for legal reasons. The report names them.
- **The suppression list is pseudonymous personal data.** It exists only so the erasure is
  honoured when the person's data is uploaded again, and holds the minimum for that: keyed
  HMAC tokens of their identifiers and an optional f/m. Keep its key in your secret store
  (`ERASURE_PROOF_SUPPRESSION_KEYS="1:<hex>,2:<hex>"`), separate from the content key. It
  can't be rotated the usual way, because the identifiers are gone and can't be re-hashed:
  `erasure-proof rotate-suppression-key` starts a new version for new entries and keeps the old
  ones for matching. **A lost suppression key means its entries can no longer be matched.**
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
- The dataset is synthetic: Faker names, templates, and a 4B model paraphrasing the prose.
  Real documents will be messier, especially German ones.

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

## Licence

MIT, see [LICENSE](LICENSE).
