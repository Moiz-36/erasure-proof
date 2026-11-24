# Decisions

One entry per real choice: what was decided, what was rejected, and why. Entries marked
**Proposed** are not settled yet; settle them in the phase named.

---

## 001 — Qdrant is the first vector database

**Status:** Decided (Phase 1)

**Decision:** Support Qdrant first, through a store adapter, so other databases can be added
later without changing the core.

**Rejected:**
- pgvector: deletes are ordinary SQL, so the soft-delete problem is mostly Postgres's
  VACUUM. That is less interesting to prove and has more setup.
- Pinecone: managed, so the storage can't be inspected to check that data is physically gone.
- Chroma: fine for demos, but its delete and compaction behaviour is less documented.

**Why:** Open source, runs in Docker, has a clear delete API, and stores data on a disk we can
inspect. Qdrant marks deleted points and removes them later when segments are optimised. That
is exactly the soft-delete risk this project has to handle, so it's a good first target.

**Consequences:** `docker-compose.yml` pins the server to the same minor version as
`qdrant-client` (1.20). Tests and the benchmark use qdrant-client's in-memory mode by default,
so they run without Docker. The physical-deletion check in Phase 3 needs the real server.

---

## 002 — Embeddings: paraphrase-multilingual-MiniLM-L12-v2, run locally

**Status:** Decided (Phase 1)

**Decision:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions).

**Rejected:**
- Hosted embedding APIs: they cost money, and sending personal data to a third party is the
  opposite of what an erasure tool should do.
- multilingual-e5: stronger, but needs `query:`/`passage:` prefixes and is slower on CPU.
  Worth revisiting if find recall or the retrieval probes look limited by the model.

**Why:** Free, handles German and English in one vector space, and runs on a laptop CPU.

---

## 003 — The synthetic dataset is built from templates, not written by an LLM (for now)

**Status:** Decided (Phase 1)

**Decision:** Documents are filled in from English and German templates, with Faker for names
and IBANs. The ground truth is recorded while each document is generated, then checked by
tests: every listed surface form is in its document, and no planted contact detail appears in a
document the ground truth doesn't list.

**Rejected (for now):** Having an LLM write the documents, as the outline planned. An LLM adds
mentions you didn't plant and drops ones you did. If the ground truth is wrong, every benchmark
number is wrong.

**Later:** Add LLM paraphrasing for realism in Phase 2, then re-run the ground-truth checks.
Documents that fail get regenerated, not hand-fixed.

**Built in:** variants ("A. Schmidt", "Frau Schmidt", upper-cased email), mentions in another
language, forwarded near-duplicates, and one **decoy**: a different person with the same name as
P01. Deleting the decoy counts as a precision failure.

---

## 004 — One chunk per document in Phase 1

**Status:** Decided, temporary

**Decision:** Each document is a single chunk (`chunk_id = "<doc_id>#0"`).

**Why:** Phase 1 documents are a few lines long. Real chunking matters for the delete-or-redact
rule in Phase 3, because a mention inside one chunk of a long document shouldn't remove the
whole document. Revisit when the dataset grows to 2,000 documents with longer texts.

---

## 005 — The deletion report: anchored hash chain, no plain hashes of identifiers

**Status:** Proposed (settle in Phase 4)

**Problem:** A SHA-256 hash chain in a JSONL file is not tamper-evident by itself. Anyone who
can edit the file can recompute every hash. Separately, a plain hash of an email or phone number
can be reversed by guessing, so under GDPR it is still personal data.

**Options:**
1. Anchor the latest hash somewhere the operator can't rewrite: a git commit, a signed RFC 3161
   timestamp, or an append-only external log.
2. For identifiers: (a) store none, only locations and counts; (b) a keyed HMAC with a key
   destroyed after verification; (c) a keyed HMAC with a key held by the data protection officer.

**Leaning:** 1 with a git commit or RFC 3161 timestamp, plus 2a. Decide what auditors need to
check before choosing 2b or 2c.

---

## 006 — The benchmark measures leaks against the ground truth, never the tool's own Verify

**Status:** Decided for the benchmark (Phase 1); Verify design proposed (Phase 3)

**Decision:** `benchmark/measure.py` only uses the ground truth. An appearance leaks if its
document is still stored and still contains a surface form of the person. A probe query leaks if
a top-k result is such an appearance.

**Why:** If Verify uses the same matching as Find, a mention that Find missed will be missed
again, and the run will be recorded as clean. Measuring against the ground truth is what makes
the benchmark honest.

**Proposed for Verify (Phase 3):**
- At least one probe that doesn't rely on Find's matching, such as asking the RAG pipeline
  about the person.
- Leaks found by Verify go back into the hit list, not just back to Erase.
- A maximum number of retries, after which the run stops as incomplete and goes to human review.

---

## Open questions

- [ ] Does Qdrant's delete physically remove data, and when? Check segments, the write-ahead
  log and snapshots. (Phase 3)
- [ ] spaCy or Presidio for German names? Test both on planted mentions. (Phase 2)
- [ ] Stopping re-ingested documents from bringing the person back: a block-list of document
  hashes won't match an edited re-upload. Option: run Find on ingestion against a suppression
  list, and record why keeping that list is justified. (Phase 3)
- [ ] The semantic cache: invalidate entries by the source chunks they came from, not only by
  text match. (Phase 2)
- [ ] The RAG demo only retrieves chunks so far. Add answer generation with a local model,
  for example through Ollama, so the RAG probe can check answers. (Phase 1 or 2)

---

## Phase 1 baseline: first numbers

The 50-document dataset (seed 7): 5 planted people, 35 appearances, plus 1 decoy. In-memory
Qdrant, top-5 retrieval, 3 probe queries per person.

| Strategy | Appearances leaked | Probe queries leaking | Decoy docs deleted | Mention docs deleted |
|---|---|---|---|---|
| None | 35/35 (100%) | 15/15 (100%) | 0/1 | 0/15 |
| Naive (owner metadata) | 20/35 (57%) | 15/15 (100%) | 0/1 | 0/15 |
| Keyword (exact name or email) | 9/35 (26%) | 13/15 (87%) | 1/1 | 6/15 |

**What it shows:**
- After a naive delete, every probe query still retrieves the person.
- Keyword delete cuts leaks, but deletes the innocent namesake and wipes out 6 meeting notes
  that only mentioned the person.
- The tool has to do better on both: fewer leaks than keyword, and no decoy or mention
  documents deleted.
