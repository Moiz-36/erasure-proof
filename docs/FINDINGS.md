# Findings: edge cases, threat model, failure modes (2026-12-08)

Every finding from three design-time analyses of Erasure Proof, run after the attack-report
fixes (DECISIONS.md 021). Each one is fixed test-first: a failing test, then the fix.

- **Sev:** P0 / Critical (must fix), P1 / High (likely, harmful), P2 / Medium-Low (possible).
- **Dup:** the same issue found by another analysis. Fixed once, under the first ID.
- **Decision:** needs the user's call before it's built (logged in DECISIONS.md as Proposed).
- **Status:** Open → Fixed (with the test that proves it) / Accepted (documented, not built).

Facts were checked against the code; "inferred" means read from the code, not reproduced.

## Summary by analysis

| Source | Total | Must fix (P0 / Critical) | High (P1) | Medium / Low (P2) | Dup of another ID | Already handled | Unique to fix |
|---|---|---|---|---|---|---|---|
| **E** Edge cases | 33 | 2 (E1, E2) | 14 | 9 | 5 | 3 | **25** |
| **T** Threat model | 17 | — | 4 (T1, T2, T3, T5) | 10 (incl. the T17 pin) | 2 | 1 (T15) | **14** |
| **F** Failure modes | 17 | 1 (F1) | 4 (F2, F3, F4, F8) | 8 | 4 | — | **13** |
| **R** Residual risks | 4 | — | — | — | — | 4 (accepted) | 0 |
| **B** Found while building fixes | 8 | — | 2 (B1, B2) | 6 | — | — | **8** |
| **All** | **79** | **3** | **24** | **33** | **11** | **8** | **60** |

Of the 60, three are documentation only (E30, T16, and the doc part of T8), and seven need
a decision first (T2, T3, F3, E16, E27, T12, B5).

---

## E — Edge cases (`skeptic-edge-case-enumeration`)

### Input

| ID | Sev | Finding | Where | Expected | Status |
|---|---|---|---|---|---|
| E1 | **P0** | A wrong but valid identifier (a typo in the email) matches nothing, and the run reports **COMPLETE**. The confirmation tells the person and DPO "erased" while their data is untouched. | `pipeline.Run.complete`, `report.from_run`, `cli.erase_cmd` | No strong-identifier hit → status `nothing_found`, not complete; the CLI asks for confirmation or `--yes` before writing that report | **Fixed** (`tests/test_findings.py::test_E1_*`, 022) |
| E2 | **P0** | The deletion report is written **after** the erasure, unguarded. If the report folder isn't writable or the disk is full, you get a traceback and data erased with no report and no root hash. | `cli.erase_cmd` (`r.write` after the `from_run` try), `report.Report.write` | Check the report folder is writable before the first delete; on a write failure still print the root hash | **Fixed** (`test_E2_*`, 022) |
| E3 | P1 | A phone given without its area code (`2215279`) is accepted (7 digits) and can never match anything. | `profile._clean_phone`, `find/content._pattern` | Reject, or warn that it can't match | **Fixed**: accepted with a warning (user's option C, `test_E3_*`) |
| E4 | P1 | Typographic apostrophe: given `O'Brien`, the text has `O’Brien` (U+2019). Missed by the exact match, and fuzzy matching splits on it. | `profile.name_key`, `find/content._pattern` | Fold `’ ʼ ´ \`` to `'` in matching | **Fixed** (`test_E4_*`) |
| E5 | P1 | Hyphenated first names written with an en dash, non-breaking hyphen (U+2011) or minus sign: `Anna–Lena`. | `find/content._pattern` | Treat every dash as a hyphen | **Fixed** (`test_E5_*`) |
| E6 | P2 | Fullwidth (`ｆｒｅｄ＠…`) or homoglyph (Cyrillic `е`) identifiers. NFC doesn't fold them. | `find/content.normalise` | NFKC for fullwidth; confusables fold for homoglyphs (see T10) | **Fixed** for fullwidth (NFKC, `test_E6_*`); homoglyphs stay with T10 |
| E7 | P2 | Internationalised email domain: `müller.de` vs `xn--mller-kva.de`. | `find/content._pattern` (email) | Match both forms | **Fixed** (`test_E7_*`) |
| E8 | P2 | Customer ID written with separators: `P01` as `P-01` or `P 01`. | `find/content._pattern` (customer_id) | Separator-tolerant, or document the limit | **Fixed** (`test_E8_*`) |
| E9 | P1 | A whitespace-only ticket (`"   "`) from a script passes, and a blank ticket goes into the report. Only `""` is caught. | `cli.erase_cmd` | Strip, then require non-empty | **Fixed** (`test_E9_*`) |
| E10 | P2 | `--max-share` takes `nan`, negatives (refuse every plan) and values over 1 (guard off). | `cli.erase_cmd` option | Accept only 0 < x ≤ 1 | **Fixed** (`test_E10_*`) |
| E11 | P2 | A thousand `--email` values: one regex per variant per chunk; slow but correct. | `find/content.find_in_text` | Bounded runtime, or a cap on identifiers | **Fixed** (`test_E11_*`) |

### Content and state

| ID | Sev | Finding | Where | Expected | Status |
|---|---|---|---|---|---|
| E12 | P1 | `.json` sources with escaped Unicode (`Müller`) are missed. Newly reachable since `.json` is scanned (021). | `stores/files.py` | Decode JSON string escapes before matching | **Fixed** (`test_E12_*`) |
| E13 | P1 | `.html` sources with entities (`fred&#64;example.net`, `&uuml;`) are missed. | `stores/files.py` | Unescape entities before matching | **Fixed** (`test_E13_*`) |
| E14 | P1 | `.eml` sources: base64 / quoted-printable bodies, and soft line breaks inside an email, are missed. The raw file is scanned as plain text. | `stores/files.py` | Decode MIME parts, or list `.eml` as not scanned | **Fixed** (`test_E14_*`) |
| E15 | P1 | Suppression key file deleted while the list still has entries: `index` stops and `doctor` flags it, but **`erase` makes a new key**, leaving the old entries unmatchable for good. | `suppress.SuppressionList._newest(create=True)` | `erase` refuses to add while entries reference a missing key version | **Fixed** (`test_E15_*`) |
| E16 | P1 | No way to lift a suppression: an erased person who becomes a customer again has their new documents blocked forever. | `suppress.py`, `cli.py` | A `lift-suppression --ticket …` command, logged | **Fixed**: `lift-suppression`, strong identifier only, own report (`test_E16_*`) |
| E17 | P1 | Empty collection, or nothing found: the report says complete. | Dup of **E1** | — | **Fixed** with E1 |
| E18 | P1 | Query-log lock held for more than 30 s, mid-erase: `RuntimeError` after the Qdrant deletes leaves a partial erasure. | `stores/query_log._locked` | Take the lock before the first delete | **Fixed** (`test_E18_*`) |

### Concurrency

| ID | Sev | Finding | Where | Expected | Status |
|---|---|---|---|---|---|
| E19 | P1 | Two first erasures at once both create key v1 and the last write wins: one entry is hashed with a key that's gone. | `suppress._write_new_key` (`write_text`, no `O_EXCL`) | `O_EXCL` create; the loser re-reads | **Fixed** (`test_E19_*`) |
| E20 | P2 | Two `erase` runs append to the suppression list at once, with no lock. | `suppress.SuppressionList.add` | Same lock as the query log | **Fixed** with E21: every `erase` holds the list's lock, so two runs queue (`test_E20_*`, mutation-checked) |
| E21 | P1 | `index` reads the gates, then `erase` adds the person, then `index` writes: the person is re-indexed. | `cli.index`, `cli.erase_cmd` | Lock shared by index and erase, or re-screen before upsert | **Fixed** (`test_E21_*`) |
| E22 | P2 | The same request run twice: the second finds nothing and its report also says complete. | Covered by **E1** (`nothing_found`) | — | **Fixed** with E1 |
| E23 | P1 | The RAG app writes a cache entry built from a chunk being deleted, after Verify's last round: the entry survives. | `pipeline.erase_person`, `stores/semantic_cache.py` | Invalidate by provenance once more at the end | **Fixed** (`test_E23_*`) |

### Temporal

| ID | Sev | Finding | Where | Expected | Status |
|---|---|---|---|---|---|
| E24 | P1 | Ctrl-C or a Qdrant outage mid-erase: half erased, no report. A re-run finishes the job, but nothing records the interruption. | `pipeline`, `cli.erase_cmd` | Run journal; the re-run's report says "resumed" | **Fixed** (`test_E24_*`): `<report_dir>/<hash>.inprogress`, header `resumes_interrupted_run` |
| E25 | P1 | Compaction takes longer than 300 s. | Confirmed by **F4** | — | **Fixed** with F4 |
| E26 | P2 | Content key rotated between requests: older reports' `id-hmac` values can't be linked any more, and the report doesn't say which key made them. | `report.start` header | Key ID (not the key) in the header | **Fixed** (`test_E26_*`) |
| E27 | P2 | GDPR one-month deadline: the request date isn't recorded. | `report.start` header | `--received YYYY-MM-DD`, days used in the report | **Fixed** (`test_E27_*`) |
| E28 | P2 | A snapshot taken during the run. | Listed at the end of the run | — | Handled |

### Permissions

| ID | Sev | Finding | Where | Expected | Status |
|---|---|---|---|---|---|
| E29 | P1 | Suppression key file created with default permissions. | Dup of **T5** | — | **Fixed** with T5 |
| E30 | P2 | Anyone with CLI and Qdrant access can erase anyone. | README Limits | Document: authorisation is the company's process | **Fixed** (README Limits) |
| E31 | P2 | A forged request (someone impersonates the data subject). | Dup of **T16** | — | **Fixed** with T16 (README Limits) |
| E32 | — | A third party holding a report but no content key learns nothing. | 005 | — | Handled |
| E33 | — | A namesake is never erased on a name alone. | 009, 019 | — | Handled |

---

## T — Threat model (`skeptic-threat-model`, STRIDE)

| ID | STRIDE | Risk | Finding | Where | Mitigation | Status |
|---|---|---|---|---|---|---|
| T1 | Tampering / Disclosure | **High** | The tool can't authenticate to Qdrant: `connect` passes only a URL (no `api_key` in `src`), pushing deployments toward an open Qdrant. Anyone on the network can read everything or re-insert the person after the report closes. | `stores/qdrant.QdrantStore.connect` | `QDRANT_API_KEY` / `--qdrant-api-key` → `QdrantClient(api_key=…)`; `doctor` fails on a non-local `http://` URL | **Fixed** (`test_T1_*`): `QDRANT_API_KEY` only (no flag); `doctor` **warns** on a remote Qdrant with no key or a key over http (022, Decided) |
| T2 | Repudiation | **High** | The report doesn't say who ran the erasure: the header has ticket, report ID and tool version only. | `report.start` | `operator` header field: `--operator`, defaulting to `getuser()@host` | **Fixed** (`test_T2_*`) |
| T3 | Tampering | **High** | The root hash fixes the report only after it's sent: an insider can build a consistent fake report and send its root. | `report.close` | Anchor the root (OpenTimestamps / RFC 3161) and/or sign with a company Ed25519 key | Accepted for now: v0.2 (user's decision); limit stated in README Limits |
| T4 | Repudiation | **High** | False attestation on no hits. | Dup of **E1** | — | **Fixed** with E1 |
| T5 | Disclosure | **High** | Suppression key file is world-readable on a shared host, and key plus list lets anyone test "was X erased?". | `suppress._write_new_key` | `os.open(…, O_CREAT\|O_EXCL, 0o600)`; refuse a looser mode | **Fixed** (`test_T5_*`): created and rotated 0600; a group/other-readable key file is refused on POSIX (v0.1.0 files need `chmod 600`) |
| T6 | Tampering | Medium | Key creation race. | Dup of **E19** | — | **Fixed** with E19 |
| T7 | Disclosure | Medium | Weak content key: any hex length accepted, so `"00"` is an 8-bit key and `id-hmac` values can be brute-forced. | `report.content_key` | Require ≥ 32 bytes | **Fixed** (`test_T7_*`): shorter or non-hex refused, one-line CLI error |
| T8 | Tampering | Medium | Prompt injection into the answers probe: a planted document tells the LLM not to repeat contact details. | `verify` (answers probe) | Partly mitigated (retrieval and names probes check raw chunks); answers never the only pass; document it | **Fixed** (`test_T8_*`, mutation-checked; README Limits) |
| T9 | Tampering (supply chain) | Medium | The embedding model is downloaded unpinned (no `revision`), so a changed upstream model alters the similarity probe silently. | `embed.SentenceTransformerEmbedder` | Pin `revision=<sha>`; `HF_HUB_OFFLINE=1` in production | **Fixed** (`test_T9_*`): pinned to `e8f8c21…`, the benchmarked revision; `HF_HUB_OFFLINE` in README |
| T10 | Tampering | Medium | Re-ingestion bypass with homoglyphs or fullwidth characters. | `find/content.normalise`, `suppress` | NFKC + confusables fold (with E6) | **Fixed** (`test_T10_*`): Cyrillic/Greek look-alikes fold to Latin in `profile.FOLD`, so Find, Verify and the gate all get it; R3 still covers the rest |
| T11 | Disclosure | Low–Med | `--show-matches` and NOT SCANNED paths print PII to stdout, so into CI logs. | `cli.find_cmd`, `cli._print_unscanned` | Refuse `--show-matches` when not a terminal unless `--force` | **Fixed** (`test_T11_*`), plus the person's identifiers in unscanned file names masked outside a terminal |
| T12 | Disclosure | Low | `mode="plain"` stores the raw profile in the suppression list (library only). | `suppress.SuppressionList.add` | Mark test-only, or remove | **Fixed**: no longer written; old entries still read (`test_T12_*`) |
| T13 | Denial of service | Low | Any local user can hold `query_log.jsonl.lock` and make erasures fail. | `stores/query_log._locked` | Take the lock before the first delete (F12); lock file 0600 | **Fixed** (`test_T13_*`, POSIX, runs in CI): lock file created 0600; the lock is checked before the first delete (E18) |
| T14 | DoS | Low | A very large source file is slow (the regexes are bounded). | `stores/files.py` | Size cap; oversized files listed as not scanned | **Fixed** (`test_T14_*`): 20 MB cap, listed as not scanned, run incomplete |
| T15 | Elevation | Low | A symlink swapped in between read and write inside the root: `_resolve` still keeps writes inside the root. | `stores/files._resolve` | Optional `O_NOFOLLOW` | Mitigated |
| T16 | Spoofing | Medium | A forged erasure request. | Outside the tool | Document in README Limits | **Fixed** (README Limits) |
| T17 | Disclosure | — | Crash tracebacks print local variables (profile, key). Checked: Typer's default is `pretty_exceptions_show_locals=False`. | `cli.app` | Set it explicitly so an upgrade can't flip it | **Fixed** (`test_T17_*`) |

---

## F — Failure modes (`skeptic-failure-mode-analysis`)

Order of operations in one run: Find → apply store by store (Qdrant, cache, query log,
files; deletes then redactions, which re-embed) → Verify (rounds) → compaction → suppression
entry (CLI) → report. Everything after the first delete can fail into a partial erasure.

| ID | Sev | Finding | Where | Mitigation | Status |
|---|---|---|---|---|---|
| F1 | **Critical** | Source-file redaction opens the file with `"w"`, which empties it **before** writing. Disk full or a crash destroys the company's original document, non-personal content included. | `stores/files.replace_chunks` | Write `<file>.tmp`, fsync, `os.replace` | **Fixed** (`test_F1_*`, 022) |
| F2 | **High** | The embedding model loads lazily and is first used by the redaction re-embed, **after** the deletes. If offline or out of memory it fails halfway: deletes done, redactions not, no report. | `embed.SentenceTransformerEmbedder`, `erase.apply` | Load the model (embed one string) before the first destructive step | **Fixed** (`test_F2_*`, 022) |
| F3 | **High** | Crash between stores: Qdrant done, files not. The suppression entry is only added **after** the run, so the next `index` re-embeds the person from the untouched sources. | `cli.erase_cmd` (suppression after `erase_person`) | Add the suppression entry before applying (an intent); run journal (E24) | **Fixed**: added before the first delete, idempotent (`test_F3_*`); the journal stays with E24 |
| F4 | **High** | `_wait_until_optimized` raises `TimeoutError` after 300 s. It escapes `erase_person` **after** the erasure: no report, and a traceback (`friendly()` doesn't know it). | `stores/qdrant.compact`, `pipeline._compact` | Catch it; record `physical: compaction not confirmed` as a gap; write the report | **Fixed** (`test_F4_*`; completeness unchanged: DECISIONS 022, Decided) |
| F5 | Medium | Killed between lowering the vacuum thresholds and the `finally` that restores them: the live collection keeps threshold 0.0001, degrading the RAG app's writes. | `stores/qdrant.compact` | Journal the old config; `doctor` detects 0.0001 and prints the restore | **Fixed** (`test_F5_*`): a killed run's lowered values are never restored as the collection's own (Qdrant's defaults 0.2/1000 instead); `doctor` warns with the PATCH to fix it now |
| F6 | **High** | Report write fails or is cut off after the erasure: `open("x")` leaves a partial file that blocks the ID. | Dup of **E2**, plus: write `.tmp` then rename | — | **Fixed** with E2 (`test_F6_*`: atomic write, works without hard links) |
| F7 | Medium | Ollama passes `check()`, then a generate call times out mid-Verify: `RuntimeError`, erasure done, no report. | `verify` answers probe | A probe error becomes probe status `error`: run incomplete, report still written | **Fixed** (`test_F7_*`): a generator error makes the retrieval probe `error`, the run incomplete, the report still written |
| F8 | **High** | Qdrant connection lost, or the default timeout hit during a large delete or scroll: partial erasure, no report, no retry. | `stores/qdrant.py` | Retry idempotent calls 3× with backoff and jitter; journal for resume | **Fixed** (`test_F8_*`, mutation-checked): every data call retried on transport errors and 429/502/503/504; resume via the E24 journal. Compaction's own calls aren't retried yet |
| F9 | Low | Snapshot listing fails (permissions) and crashes the run. | `pipeline._compact` | Gap `snapshots: unknown` | **Fixed** (`test_F9_*`): snapshots that can't be listed become a `snapshots_unknown` gap; any compaction error becomes `compaction failed`; compaction's calls are retried (F8) |
| F10 | Medium | Crash mid-append leaves a cut-off last line in the suppression list: `gates()` raises, so **every `index` stops**. | `suppress.SuppressionList.entries` | Skip a cut-off *last* line with a warning; fsync appends | **Fixed** (`test_F10_*`): a cut-off last line is skipped with a warning and removed by the next `add`; appends are fsynced; damage elsewhere still raises |
| F11 | High | Key lost or overwritten. | Dup of **E15**, **E19** | — | **Fixed** (doc): E15 and E19 in code; README says to back up both keys with the list |
| F12 | Medium | Lock stuck for more than 30 s mid-run. | Dup of **E18** | — | **Fixed** with E18 |
| F13 | Low | Disk full during the query-log rewrite: the old log is intact, but a stale `.tmp` is left. | `stores/query_log._rewrite` | Remove `.tmp` on error | **Fixed** (`test_F13_*`) |
| F14 | Medium | Find and Verify scan every chunk each round (1.2 GB seen for 2,000 docs): out of memory mid-run on large stores. | `find`, `verify` | Stream pages; don't hold hits for everything | **Not reproduced** (measured 2026-12-09): on 2,000 docs Find peaks at 0.7 MB and Verify at 1.2 MB with tracemalloc; both already stream pages. The "1.2 GB" was a misreading. No change |
| F15 | Medium | The RAG app writes during the run. | Dup of **E23** | — | **Fixed** with E23 |
| F16 | Medium | Exit codes don't tell "failed before deleting" (safe) from "failed after deleting" (partial). | `cli.main`, `cli.erase_cmd` | Exit 1 = nothing changed, exit 2 = partial | **Fixed** (`test_F16_*`): exit 2 after the first change (the E24 journal says so), with a re-run hint; exit 1 = nothing changed |
| F17 | Medium | No run journal, so an interrupted run leaves no trace and can't be resumed or reported. | `cli.erase_cmd` | `<report_dir>/<id>.inprogress` | **Fixed** with E24 (journal per ticket; resume is recorded, not automatic) |

---

## G — Second failure-mode review (2026-12-28)

Found after v0.1 by running the failure-mode analysis again on the finished code. Each was
reproduced, then fixed test-first in `tests/test_failure_modes.py` (DECISIONS 024). Tested with
in-memory Qdrant, and the main paths against a real Qdrant 1.20.2 (Windows build, G18).

| ID | Risk | Finding | Fix | Status |
|---|---|---|---|---|
| G1 | **Critical** | A run that died after the Qdrant delete lost the owner tags, so the re-run missed source files and cached answers and still said `complete`. | The vector store is erased last; in a batched redaction the chunk that ties a name to the person is written last | **Fixed** (`test_G1_*`) |
| G2 | **High** | A re-run didn't compact stores only the dead run had changed. | A resumed run compacts every store | **Fixed** (`test_G2_*`) |
| G3 | Medium | After fixing what an `incomplete` report listed, the re-run said `nothing_found` and could never be confirmed. | The journal is kept; the new report says `finishes_incomplete_report`. A re-run without all the first run's identifiers is refused | **Fixed** (`test_G3_*`) |
| G4 | **High** | An empty or cut-off suppression key file was used as a key. | Keys under 32 bytes are refused; new keys are fsynced | **Fixed** (`test_G4_*`) |
| G5 | **High** | U+2028, U+2029 or U+0085 in a question split its log row in two and lost its `user_id`. | Only a newline ends a row | **Fixed** (`test_G5_*`) |
| G6 | Medium | One log line that isn't valid UTF-8 stopped every erasure. | It is a record like any other; `doctor` reads it too | **Fixed** (`test_G6_*`) |
| G7 | **High** | A source folder that couldn't be opened was skipped without a word. | Listed as not scanned, so the run is incomplete; unreadable files too | **Fixed** (`test_G7_*`) |
| G8 | Medium | `rescreen`: a compaction timeout after deleting was a crash, and the re-run never compacted. | Reported, exit 2; `--apply` always compacts | **Fixed** (`test_G8_*`) |
| G9 | **Critical** | Only the text and the owner tag were searched, not other payload fields (`author`). | Every string and whole number in the payload is searched and redacted, in Find, Verify, the upload gate and `rescreen` | **Fixed** (`test_G9_*`) |
| G10 | **High** | An answer being written during an erasure was cached after it. | `ask` re-reads the sources after caching and drops the entry if one changed | **Fixed** (`test_G10_*`) |
| G11 | **High** | `index` emptied the live collection before uploading. | New points go in first, then stale ones are deleted, then it compacts | **Fixed** (`test_G11_*`) |
| G12 | **High** | Everything was sent in one request; Qdrant's default limit is 32 MB (about 4,000 chunks). | Batches of 256 | **Fixed** (`test_G12_*`) |
| G13 | **High** | A file name that isn't valid UTF-8 (Linux) crashed the output and the report, after the erasure. | Written as an escape in both | **Fixed** (`test_G13_*`) |
| G14 | Medium | Points another tool created: deletes missed them and redaction added a second copy. | Their real point IDs are used, and named in the report. Another payload format is refused before any change; `doctor` flags it | **Fixed** (`test_G14_*`) |
| G15 | Medium | An Ollama connection cut off mid-answer ended the run without a report. | Any generator failure is probe status `error` | **Fixed** (`test_G15_*`) |
| G16 | Medium | U+2028 in a ticket or path made a genuine report fail `verify-report`. | Only a newline ends an entry | **Fixed** (`test_G16_*`) |
| G17 | Low | `rescreen` deleted before loading the model. | The model is loaded first | **Fixed** (`test_G17_*`) |
| G18 | **High** | Found on a real server: Qdrant never vacuums a segment under 100 points, so erased text stayed on disk in small collections while the report said `compacted`. | Small segments are merged or rewritten, then the server is asked whether any segment still holds deleted points | **Fixed** (`test_G18_*`) |

---

## T18–T28 — Second threat model (2026-12-28)

Fixed test-first in `tests/test_threats.py` (T18 in `tests/test_failure_modes.py`; T28 is CI
configuration, no test). DECISIONS 025.

| ID | Risk | Finding | Fix | Status |
|---|---|---|---|---|
| T18 | High | Docker published Qdrant to the whole network without a key, and `doctor` said "ok". | Compose and the suggested command bind to 127.0.0.1; `doctor` tests whether the network address answers | **Fixed** |
| T19 | High | Write access to the suppression list was enough to have `rescreen --apply` delete anyone. | Plain entries are refused; `rescreen` has `--max-share`, per erased person | **Fixed** |
| T20 | High | Owning one chunk erased every record with that `doc_id`, other owners' included. | Another owner's record is never deleted for its `doc_id`; untagged ones under a shared ID go to review | **Fixed** |
| T21 | High | Identifiers on the command line stay in shell history and process logs. | `--person FILE`, `--person -` (stdin), or be asked in a terminal | **Fixed** |
| T22 | Medium | A long run of digits made the upload gate's work grow with its square. | A phone candidate is limited in length | **Fixed** |
| T23 | High | An unfinished run could be finished for another person. | Fixed with G3 (`test_G3_*`) | **Fixed** |
| T24 | Medium | Rewriting a 0600 log or list could make it readable by others (POSIX). | The mode is kept; new files are 0600 | **Fixed** |
| T25 | Medium | With `HTTP_PROXY` set, traffic to a local Qdrant or Ollama, API key included, went to the proxy. | Local addresses are reached directly; `doctor` flags a remote Ollama without https | **Fixed** |
| T26 | Medium | Terminal escape codes in a document or file name were obeyed, so an upload could draw "COMPLETE". | Control characters are shown as text | **Fixed** |
| T27 | Medium | `followup --event` wrote whatever it was given into a permanent report. | Emails, phone numbers and IBANs are refused, by shape | **Fixed** |
| T28 | Low | CI actions were pinned to tags, which can be moved. | Pinned to commits | **Fixed** |

---

## R — Residual risks from the threat model (accepted, documented)

| ID | Risk | Why it's accepted | How it's watched | Status |
|---|---|---|---|---|
| R1 | The tool can only vouch for the stores it was given. | Backups and other systems are out of reach by design. | Listed as the `outside_tool` gap in every report; the DPO reviews it | Accepted |
| R2 | A malicious operator with full host access can still lie. | No tool can stop the person running it; anchoring and signing (T3) only make a lie provable later. | T3, once built | Accepted |
| R3 | Deliberately disguised re-uploads (homoglyphs, images of text) can beat the ingestion gate. | The gate targets realistic re-uploads, not an adversary. | The names probe and the review flow | Accepted |
| R4 | The suppression list holds pseudonymous tokens. | Inherent to honouring an erasure (018). | The key stays in a secret store (T5) | Accepted |

---

## B — Found while building the attack fixes (021), not by the analyses

These came up while I was writing the 021 fixes. I didn't record them at the time.

| ID | Sev | Finding | Where | Expected | Status |
|---|---|---|---|---|---|
| B1 | **P1** | **A bug added in 021.** The query-log carry-over reads the bytes appended after the snapshot. If a writer was halfway through a line when the snapshot was taken, the line is split: the first half is parsed as one raw record and the rest as another, so the rewritten log holds two broken lines instead of one question. | `stores/query_log._rewrite` (`tail = …[len(data):]`) | Snapshot up to the last newline only; the cut-off part goes with the tail | **Fixed** (`test_B1_*`) |
| B2 | P1 | The share guard (021) counts only the vector store. A junk identifier that matches most of the source files or the query log isn't stopped. | `cli._too_much` | Count each store against its own size | **Fixed** (`test_B2_*`): every store against its own size, same floor and `--max-share` |
| B3 | P2 | Latin-1 fallback for source files: in a Windows-1252 file, `’` (0x92), `€` and `„` decode to control characters, so E4's apostrophe folding can't apply to them. Bytes still round-trip unchanged. | `stores/files._read` | Try cp1252 before latin-1, keeping the same write-back rule | **Fixed** (`test_B3_*`): utf-8, then cp1252, then latin-1; bytes still round-trip |
| B4 | P2 | `friendly()` turns **every** `RuntimeError` into one line. A `RuntimeError` from a library bug loses its traceback unless `ERASURE_PROOF_DEBUG=1` is set. | `cli.friendly` | A project-own `ErasureProofError` for user-facing messages; other `RuntimeError`s keep the traceback | **Fixed** (`test_B4_*`): `errors.ErasureProofError` (a RuntimeError subclass) for every user message; `friendly()` only shortens those |
| B5 | P2 | Input limits from 021 may reject real data: customer IDs shorter than 3 characters, and phones shorter than 6 digits (some internal extensions). | `profile._clean_customer_id`, `_clean_phone` | Keep as decided in 021, or allow an override | **Decided**: kept, no override (022, the user, 2026-12-09) |
| B6 | P2 | Only Italy keeps the zero after the country code. San Marino (+378) and Vatican City (+379) numbers would lose a meaningful leading zero. | `profile._KEEPS_ZERO` | Add them, or document | **Fixed** (`test_B6_*`): 378 and 379 keep the zero |
| B7 | P2 | `test_attack.py` B1 still has its `ü` as literal combining characters in the source, which can't be seen when reading the code. | `tests/test_attack.py` | Write it with `̈` escapes like E1–E3 | **Fixed** (`test_B7_*`: a guard over every test file) |
| B8 | P2 | **From the F1 fix.** A redacted source file is swapped in as a new file, so on Linux/macOS it gets default permissions, not the original's mode or owner. Can't be test-driven on Windows (no POSIX modes). | `stores/files.replace_chunks` | `shutil.copymode` from the original before the swap; a test that runs on POSIX CI | **Fixed** (`test_B8_*`, POSIX, runs in CI): `shutil.copymode` before the swap; owner/group stay the process's |

---

## Not covered by any analysis yet

These analyses read the design; none of them is a full audit. Not run yet:
`security-review` (the diff), `compliance-review` (GDPR Art. 17 claims), `code-review`
(correctness bugs), and `testing-strategy` (gaps in the tests: 343 on 2026-12-09). Most rows above are
inferred from the code, not reproduced; the TDD step reproduces each one before fixing it.

---

## Decisions that were needed before building (all decided and built, see DECISIONS.md 022)

| Finding | Question | Recommendation |
|---|---|---|
| T2 | What identifies the operator in the report? | `getuser()@hostname`, overridable with `--operator` |
| T3 | Anchor or sign the root now, or in v0.2? | v0.2 (planned); document the limit now |
| F3 | Add the suppression entry **before** applying? (A failed run then leaves the person suppressed but not fully erased.) | Yes: a suppressed-but-not-erased state is safe; the reverse is not |
| E16 | Add a way to lift a suppression? | Yes, ticket-bound and written to its own report |
| E27 | Record the request date? | Optional `--received`, shown as days used |
| T12 | Plain-mode suppression | Remove it from the public API |

## Suggested fix order

1. **P0 / Critical:** E1, E2 (+F6), F1, then B1 (a bug I added in 021)
2. **High, before the first delete:** F2, F4, F3, T1, T5 + E19, F8
3. **P1:** E3, E4, E5, E9, E12, E13, E14, E15, E18, E21, E23, F7, F10, T7, F16 + F17 + E24
4. **P2 / Low:** the rest, plus the doc-only items (E30, T16, T8)
