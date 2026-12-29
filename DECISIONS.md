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

## 005 — The deletion report: no personal data, no identifier hashes; keyed content hashes

**Status:** Decided by the user (2026-11-29), with the corrections at the end. Report to build in
Phase 4; the suppression key versions (point 2) are built.

**Problem:** A SHA-256 hash chain in a JSONL file is not tamper-evident by itself. Anyone who
can edit the file can recompute every hash. Separately, a plain hash of an email or phone number
can be reversed by guessing, so under GDPR it is still personal data.

**Decision:** The report stores no personal data and no hashes of identifiers. It links to the
person only through the company's own request ticket ID. Content hashes are keyed hashes
(HMAC-SHA256) made with a key the company holds. The hash chain uses plain SHA-256 and needs no
key.

| Stored | Not stored |
|---|---|
| Company ticket ID, report ID, timestamps | Name, email, customer ID, in any form |
| Locations (collection, point ID, chunk number) | Text of any chunk, before or after redaction |
| Keyed hash of each deleted or redacted chunk | Hashes of identifiers, salted or not |
| Match type, confidence, decision, reviewer | The queries used in verification, in plain text |
| Every probe, its threshold and result | Anything the tool cannot reach (listed as a gap instead) |
| Previous-entry hash and the final root hash | |

**Who holds what:**
- **HMAC key (content hashes):** the company, in its own secret store (an environment variable
  locally, a key manager in production). The tool reads it at runtime and never writes it
  anywhere.
- **Hash chain:** no key at all. Anyone with the report can check it hasn't been edited.
- **Signing key (version two, optional):** the company. The public key goes to auditors so they
  can confirm who produced the report.
- **The tool author:** nothing. The tool holds no keys and phones home to nobody.

**Rejected:** storing salted hashes of the identifiers (the earlier suggestion).

**Why:** a hash that the company can match back to a person is still pseudonymous personal data
under GDPR. Keeping it in a long-lived report would quietly re-create the data we just erased.
Emails are also easy to guess, so a hash with a known salt can be brute-forced. The company's own
request log already ties the ticket to the person; the report doesn't need to repeat that.
Content hashes are different: chunks are long, unguessable text, and keying them stops an
outsider from testing guesses. (See point 3 below: they are not what blocks re-uploads.)

**Consequence:** if the company loses the HMAC key, old reports stay valid (the chain still
checks), but chunk hashes can no longer be matched. Say this in the README.

**Corrections and additions (decided by the user, 2026-11-29):**

1. **Anchor: the root hash goes out with the confirmation.** A chain without a key only proves
   the file is internally consistent, not that it is the original: whoever edits it can
   recompute every hash (the earlier "anyone can check it hasn't been edited" overclaimed). So
   the root hash is sent to the person being erased, with the erasure confirmation. They are
   the clearest outside party the company can't edit; they don't need to understand it, and
   if a regulator asks, their copy settles which report is the original.
   - **The data protection officer gets a copy too.** Costs nothing, a second holder.
   - **Rejected: a git commit as the anchor.** The company controls the repo and can rewrite
     history, so it doesn't fix the problem.
   - **Optional, not required for v1: a timestamp service** (OpenTimestamps or RFC 3161). The
     strongest anchor, cheap to add later.
   - **Rule this creates: a report is closed once its root is sent.** Later events (a backup
     expiring, a snapshot deleted) go into a new follow-up report whose first entry is the
     previous root. Otherwise any appended line changes the root and breaks the anchor.
2. **Suppression-list key: separate, in the company's secret store** (settles 018.3). The two
   keys have different lifetimes. The content-hash key can be rotated freely. The
   suppression-list key can't be rotated the usual way: rotating means re-hashing, and the
   identifiers are gone. So every suppression entry stores its key version, old versions are
   kept for matching, and new entries use the newest. The README says plainly that the list is
   pseudonymous personal data, kept only so the erasure is honoured, and holds the minimum
   needed for that. **Built 2026-11-29:** `Entry.key_version`, `SuppressionList.keys()` (from
   `ERASURE_PROOF_SUPPRESSION_KEYS="1:<hex>,2:<hex>"`, else the local key file),
   `rotate_key()` and `erasure-proof rotate-suppression-key`. An old bare-hex key file is read
   as version 1. A missing version stops the gate with an error naming it, instead of quietly
   letting those people through.
3. **Content hashes serve as evidence in the report and catch exact copies; re-uploads are
   blocked by the gate (018), not by hashes.** (Replaces "they are also needed for the
   re-upload block-list" above: a doc-hash list stops 0% of edited re-uploads.)

**Built (Phase 4, 2026-12-01):** `erasure_proof/report.py`. `erase --apply` now needs
`--ticket` and writes `data/runtime/reports/<id>.jsonl` plus `<id>.confirmation.txt` (the text
with the root to send). Entry types: header, action (location, point ID, action, reason, match
types, content hash, decided_by), stale, near_copy, probe, review ("not this person"), gap, close.
Each record's content hash is taken just before Erase changes it (`pipeline._hash_before`).
Before writing, every ID is screened against the profile, and the whole report is scanned
again; a report that still contains an identifier is refused. `erasure-proof verify-report
<file> --root <hash>` checks the chain and the anchor; `erasure-proof followup <file> --event
kind=ref` writes a follow-up whose header names the previous root. Tests: `tests/test_report.py`,
including that a consistent rewrite passes the chain check and fails only against the sent root.

**005.4 — Decided by the user (2026-12-01): the content key.** An ID that itself contains an
identifier (a source file called `fred_hernandez.txt`) is replaced by `id-hmac:<hash>`, keyed
with `ERASURE_PROOF_CONTENT_KEY`. Without a content key, a random key per report.
- **Chosen: (b) the content key.** The company can recompute the hash and confirm "this entry
  was fred_hernandez.txt", so the report can answer "which file was deleted?" in an audit.
- Rejected: (a) a random key per report (Claude's recommendation). Nobody can link the hash
  back, but the report can then only say that *a* file was deleted, not which.
- **What this costs, to defend in an interview:** for the key holder these hashes are
  matchable, so they are pseudonymous data inside the report, which is what 005 otherwise
  avoids. Why it's acceptable: only the key holder can test a guess, the hash covers a file
  name and not a bare identifier, the same company already holds the ticket-to-person link in
  its request log, and it appears only when an ID itself contains the person. Outsiders with
  the report but not the key learn nothing. Test: `test_an_id_holding_an_identifier_is_replaced`
  (same key, same hash; no key, unlinkable).

---

## 006 — The benchmark measures leaks against the ground truth, never the tool's own Verify

**Status:** Decided for the benchmark (Phase 1); Verify design decided in 015 (2026-11-28)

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

## 007 — Answer generation: a local model through Ollama, default llama3.1:8b

**Status:** Decided (2026-11-26): `llama3.1:8b` is the default (`generate.py`).

**Why llama3.1:8b:** gemma3:4b said "Ich weiß es nicht" while the data was retrievable. For a
leak probe a false "I don't know" is the dangerous failure: it reports clean when it isn't.
llama3.1 answered in both languages. Speed is the cost: about 6 s per answer once loaded
(26 s for the first, cold). Re-checked 2026-11-26 through `OllamaGenerator`: the German answer
gave the IBAN, the English one the email, so the answer check catches both. The dataset
paraphraser (010) stays on gemma3:4b; that's a different job and the dataset is already built.

**Decision so far:** `erasure_proof/generate.py` sends the top-k chunks to Ollama's
`/api/generate` with temperature 0 and a fixed seed, using only the standard library (no new
dependency). The prompt tells the model to use only the numbered passages and to say when it
doesn't know.

**Model options (all already installed locally):**
- `gemma3:4b` (current default): about 6–13 s per answer on this laptop, answers in German and
  English.
- `llama3.1:8b`: likely better answers and German, about twice as slow. The probe runs several
  questions per person, so speed adds up at 50 people.
- `mistral:7b`, `phi:3b`: not tested.

**Rejected:** hosted LLM APIs, for the same reason as hosted embeddings (002).

**Why determinism matters:** the RAG probe checks the answer for the person's data. If the
answer changes between runs, a probe could pass once and fail the next time for no reason.

**First observation (2026-11-24):** asked "What do we know about Fred Hernandez?", the model
returned P01's email and IBAN *and* the decoy namesake's email and IBAN, as if they were one
person. That is the same-name problem showing up in the answer, not just in retrieval, and a
good demo-video moment.

**German test (2026-11-24), same 5 chunks for every model:**
- `gemma3:4b`: "Ich weiß es nicht." A false "clean" answer. As a probe this is the dangerous
  failure: the data is retrievable, but the probe would report no leak.
- `llama3.1:8b`: full answer with P01's email and IBAN, and noticed the decoy's IBAN "doesn't
  match".
- `mistral:7b`: full answer, cites doc IDs, mixes in the decoy's call with Jessica Serrano.
- Timings in this test included loading the model cold, so they don't compare speeds yet.

**Consequence for Verify:** a model that refuses to answer makes a leak probe pass falsely, so
the probe must not rely only on the answer text. Retrieval results checked against the ground
truth stay the main measure (006), and the answer check comes on top of them.

---

## 008 — The person profile: strong vs weak variants, matched by key

**Status:** Decided (2026-11-25); choice 1 changed 2026-11-29 (optional gender, see below).
Built in `src/erasure_proof/profile.py`.

**Decision so far:**
- Each variant is **strong** (email, phone, IBAN, customer ID: unique to one person) or
  **weak** (name forms: two people can share them). Find will treat a weak hit as high
  confidence only with a strong identifier nearby. Otherwise it goes to human review.
- Matching compares **keys**, not raw text: email lower-cased, phone reduced to the national
  digits, IBAN without spaces, names case-folded with ü→ue and dots removed. So
  "FRED.HERNANDEZ@EXAMPLE.NET" doesn't need its own variant.
- The profile is built only from what the request contains. It never imports the benchmark
  generator, so the ground-truth test (`test_every_planted_surface_form_is_matched`) is a real
  check.

**Choices (decided 2026-11-25: 1 and 2 accepted; 3 and 4 stand as written):**
1. **No gender input.** Every salutation (Mr/Ms/Mrs/Herr/Frau + surname) is generated. Asking an
   erasure requester for extra personal data goes the wrong way under data minimisation, and
   salutations are weak, so a wrong-gender form can't trigger a delete on its own.
   *Alternative:* take an optional gender to cut false review items.
   **Changed 2026-11-29: optional gender, `Profile.gender` ("f"/"m"), `--gender` in the CLI.**
   Spreading (019) made it necessary: without it there is no way to tell Fred's "Mr. Hernandez"
   from a relative's "Mrs. Hernandez" in the same ticket. It usually comes from the CRM record
   (the salutation the company already writes letters with), so the requester isn't asked for
   anything new. It **never narrows what Find looks for**: every salutation is still matched,
   so a wrong salutation in the text is never missed. It only decides which salutations
   spreading may raise. The hashed suppression list keeps it in the clear: "f" or "m" alone
   identifies nobody. Leave it empty for anyone who doesn't use Mr./Ms.; the tool then falls
   back to the mixed-salutation rule (019).
2. **No surname on its own.** "Jones" alone would flag every Jones in the company. A surname
   counts only with a first name, an initial or a salutation. *Cost:* "talked to Jones today"
   is missed. Measure how often that happens once the LLM-paraphrased dataset exists.
3. **Umlauts:** both spellings are generated ("Mueller" and "Muller"), not just the
   correct one.
4. **Not handled yet:** nicknames (Bob/Robert), Gmail dot and plus aliases. Typos
   are handled by fuzzy matching in Find, not by more variants (see 011).

**Honest limit:** variant recall is 100% on the current dataset, but I wrote the variant rules
knowing which forms the generator produces. The LLM-paraphrased documents (003, "Later") are
the real test.

---

## 009 — Find confidence: high needs a strong identifier in the same chunk

**Status:** Decided (2026-11-25). Built in `src/erasure_proof/find/`.

**Decision so far:**
- **high**: the chunk is tagged with the person's customer ID, or it contains one of their
  strong identifiers (email, phone, IBAN, customer ID). Erase will act only on high hits.
- **review**: the chunk contains only name forms. It might be a namesake, so it goes to a human
  review list, and Erase leaves it alone.
- "Nearby" means "in the same chunk" for now. Chunks are a few lines long (004). Once long
  documents are split, it becomes a character window.
- Content matching searches for the person's known identifiers with tolerant regexes. It
  doesn't extract every email or phone from the text and compare them, so an over-greedy
  extractor can't hide a real mention.

**Rejected:** treating a full-name match as high. That is exactly how the keyword baseline
deleted the decoy.

**Bug the tests caught:** dots are allowed between name parts ("F.Hernandez"), so
"Fred Hernandez" also matched `fred.hernandez` inside the *namesake's* email. Names now can't
touch an `@`. Redacting half an email address would have been a silent Erase bug.

**Decided (2026-11-25):** name-only hits stay in review and are never auto-deleted. The review list is the accepted price of zero wrong deletes. Revisit if the full-size review load is unworkable.
- 10 of 35 real appearances land in review (name-only meeting notes and emails). That is the
  price of zero high false positives. Is a review list of 11 documents for 5 people acceptable,
  or should a full name plus "no other person with that name in the store" count as high?
  That would need a name-collision check, and it would get the decoy case wrong whenever the
  namesake isn't indexed yet.

### Phase 2: first Find numbers (50-doc dataset, seed 7, in-memory Qdrant)

| Metric | Result |
|---|---|
| Find recall, high confidence | 25/35 (71%) |
| Find recall, high + review | 35/35 (100%) |
| False positives, high (would delete someone else's data) | 0 |
| False positives, review | 1 (the decoy namesake's CRM note) |
| Human review load | 11 documents |

Same limit as 008: the templates are known, so 100% here is a ceiling. The LLM-paraphrased,
2,000-document dataset is the real measurement.

---

## 010 — The full-size dataset: LLM paraphrasing behind placeholders, plus hard forms

**Status:** Decided (2026-11-25). Built in `benchmark/dataset.py` and
`benchmark/paraphrase.py`. This is the "Later" part of 003.

**Size:** 2,000 documents, 50 planted people, 5 decoys (namesakes of P01–P05), 20 staff.
That gives 355 ground-truth appearances.

**How the LLM is used without breaking the ground truth:**
1. Every identifier in a document (all names, emails, phones and IBANs of every person and staff
   member) is swapped for a token like `⟦3⟧`. Longest first, so "Herr Schmidt" becomes one token.
2. The model (`gemma3:4b`) rewrites the masked text: same language, same facts, different
   wording.
3. The tokens are swapped back. If the model dropped a token or invented one, the rewrite is
   thrown away (one retry with another seed, then the template text is kept). Repeating a
   token is allowed; it just adds another mention.
4. Forwards are rebuilt from their (paraphrased) original ticket, so they stay true
   near-duplicates.
5. Every model answer is cached in `data/dataset/paraphrase_cache.jsonl`, which is committed.
   Rebuilding the dataset needs no Ollama and gives the same bytes.

**Why placeholders and not "let the LLM write freely, then fix the ground truth":** a model
writing freely invents forms ("Fred", "Mr H.") that nobody planted. You'd have to label them by
hand, and a wrong label makes every number wrong (003). With placeholders the model can't
touch identifiers at all.

**The trade-off:** the LLM varies the *prose*, not the *names*. Hard name forms are planted
deliberately instead: 30% of name mentions use a form the profile may not cover, and each is
tagged in the ground truth (`form`):
`reversed` ("Schmidt, Anna"), `lowercase`, `nickname` ("Kathi" for Katharina), `typo`
("Schmdit"), `surname_only` ("Schmidt"). Find recall is now reported per form, so the misses
show up in the numbers instead of being designed away.

**Choices (all three accepted 2026-11-25):**
1. `gemma3:4b` for paraphrasing: about 10 s per document and it kept every token in testing.
   `llama3.1:8b` took 20–65 s and repeated tokens. Paraphrasing isn't the probe model (007),
   so speed wins here.
2. Only the ~305 documents that contain people are paraphrased. The ~1,645 filler documents stay
   on templates (that would be about 5 more hours on this laptop). `--paraphrase-fillers` turns
   it on. *Cost:* fillers are repetitive, which makes retrieval look easier than it is.
3. Hard-form rate of 30%: a guess, not measured from real data. Say so in the README.

### Full-size numbers (2,000 docs, 50 people, 5 decoys, paraphrased; 2026-11-25)

Paraphrasing: 279 of 305 documents rewritten by gemma3:4b. In the other 26, the model dropped a
token, so they kept the template text.

**Baselines** (top-5 retrieval, 3 probe queries per person):

| Strategy | Appearances leaked | Probe queries leaking | Decoy docs deleted | Mention docs deleted |
|---|---|---|---|---|
| None | 350/350 (100%) | 128/150 (85%) | 0/5 | 0/150 |
| Naive (owner metadata) | 200/350 (57%) | 100/150 (67%) | 0/5 | 0/150 |
| Keyword (exact name or email) | 104/350 (30%) | 48/150 (32%) | **5/5** | 46/150 |

**Find:**

| Metric | Result |
|---|---|
| Recall, high confidence | 250/350 (71%) |
| Recall, high + review | 330/350 (94%) |
| False positives, high | **0** |
| False positives, review | 5 (exactly the 5 decoy namesakes) |
| Human review load | 85 documents for 50 people |

| Form | Found |
|---|---|
| standard | 314/314 (100%) |
| reversed | 9/9 |
| lowercase | 7/7 |
| typo | **0/11** |
| surname_only | **0/8** (by design, 008) |
| nickname | **0/1** |

**What it shows:**
- Every miss is a hard form the profile doesn't cover yet. Typos are the biggest gap, which is
  what rapidfuzz is for.
- The keyword baseline deletes all 5 namesakes. Find flags none of them high.
- "None" only leaks 85% of probe queries, not 100%: at 2,000 documents, some probe queries
  (mostly email-only queries) don't retrieve the person even before anything is deleted. That's
  an embedding-model limit, so the retrieval leak rate is a lower bound on what's exposed.
- **Bug found at scale:** "Maria-Theresia Renner" was written "M. Renner", but the profile only
  produced "M.-T. Renner". It now also generates the first-initial-only form for double
  first names (regression test added).

---

## 011 — Fuzzy name matching for typos

**Status:** Decided (2026-11-25): choices 1, 2 and 3 accepted as written. Built in
`src/erasure_proof/find/content.py`, on by default.

**What it does:** after the exact pass, Find slides over the words of each chunk and compares
them with every name variant of two or more words (key-normalised, so case and umlauts don't
count). A run of words matches when every word is exact except one, and that one is:
- at least **5 letters** long (`FUZZY_MIN_LEN`), and
- at most **1 edit** away (`FUZZY_MAX_EDITS`), using OSA distance from rapidfuzz, so swapping
  two neighbouring letters counts as one edit, like a dropped or doubled letter.

"Mark Wtason" and "Kata Klineglhöfer" match. "Mark Wilson", "Mork Wtason" and a bare
"Wtason" don't. Exact matches win where both hit the same place.

**Rules kept:** fuzzy hits are name hits, so they are weak and follow 009: high only next to a
strong identifier, otherwise review. Emails, phones and IBANs are never fuzzy, because a
near-miss there is usually a different person. One-word variants aren't fuzzed, so the
surname-only rule (008) holds.

**Numbers (2,000 docs, same dataset as 010):**

| | Before | After |
|---|---|---|
| Typo forms found | 0/11 | 11/11 |
| Recall, high + review | 330/350 (94%) | 341/350 (97%) |
| False positives, high | 0 | 0 |
| False positives, review | 5 (the decoys) | 5 (the same decoys) |
| Review load (documents) | 85 | 96 |

**Choices (decided 2026-11-25: all three accepted):**
1. **Edit budget: 1 edit, words of 5+ letters.** *Alternative:* 2 edits for words of 10+
   letters ("Klingelhöfer" written "Klingelhoefr"). More recall, more risk of hitting a
   different person with a similar long name.
2. **Fuzzy hits go to review unless a strong identifier is in the chunk** (same as 009).
   *Alternative:* never let a fuzzy hit be high, even next to an email. Safer, but a typo in a
   ticket that also has the email would wait for a person.
3. **On by default.** `find_in_text(..., fuzzy=False)` turns it off.

**Honest limit:** the generator only makes one kind of typo (two neighbouring letters
swapped), and I wrote the matcher knowing that. 11/11 is a ceiling, not a real-world rate.
The fair test is typos the generator doesn't make: dropped letters, OCR errors, and typos in
the first name.

---

## 012 — Name recognition: spaCy directly, not Presidio; not part of Find's match yet

**Status:** Decided (2026-11-26). 1: spaCy directly, not Presidio. 2: NER stays out of Find's
matching. 3: options **a now, c in Phase 3** (Verify cross-check, built 2026-11-29, see below). Measured with `python -m benchmark ner`
(`benchmark/ner_eval.py`, results in `benchmark/results/ner.json`). spaCy and Presidio are in an
optional dependency group (`uv sync --group ner`), so the core install stays small.

**The test:** 367 planted name mentions in the 2,000 documents (ground truth, 006). A mention
counts as found when a PERSON span overlaps it. Both tools used the same models,
`en_core_web_md` and `de_core_news_md`, so the test shows what Presidio adds on top of spaCy.

| | spaCy | Presidio |
|---|---|---|
| Names found | 357/367 (97%) | 357/367 (97%) |
| English / German | 98% / 97% | 98% / 97% |
| Whole name covered by the span | 322/367 | 322/367 |
| Surname alone / nickname | 6/8 / 2/2 | 6/8 / 2/2 |
| Speed | 74 docs/s | 57 docs/s |
| PERSON spans that aren't a name | 418 | 422 |

**What the numbers say:**
- **Presidio adds nothing for names.** Its name recogniser *is* spaCy. Its other recognisers
  (email, phone, IBAN) do what Find already does better, because Find searches for the
  person's known identifiers instead of every email-shaped string. It is slower and pulls in
  more dependencies.
- **German has many false positives:** 414 of 2,526 German PERSON spans aren't names, mostly
  document headers ("Release-Notiz" 231 times, "Besprechungsnotiz" 146), and even two IBANs and
  an email. English has 4 of 1,967.
- **NER and Find miss different things.** Per mention: both find 349, only Find 8, only NER 8,
  neither 2. NER misses forms Find catches ("Herr Förster", "Meta Hövel", "J. Evans",
  lowercase names). NER catches what Find leaves out on purpose: 6 of the 8 surname-only
  mentions and the nickname.

**Proposed:**
1. **Use spaCy directly, not Presidio**, wherever a name recogniser is needed.
2. **Don't put NER into Find's matching for now.** Find is already at 97% and NER can't say
   *whose* name it is. Its only gain is surname-only and nickname mentions.
3. **Options for those 9 misses (your call):**
   a. leave them to Verify's retrieval probes (no change to Find);
   b. a surname that spaCy tags as a person goes to **review**, never high. That changes 008's
      "surname alone is never a variant", and every other person with that surname in the
      company lands in review too. Measure the review load before deciding;
   c. use spaCy in Verify as a cross-check: after Erase, any PERSON span next to a former hit
      gets flagged.
   I'd pick **a now and c in Phase 3**. b costs a lot of review work to catch 6 mentions.

**012.3c built (2026-11-29, decided by the user: build it, half a day, warn-only if German is
too noisy).** `src/erasure_proof/verify/names.py`, the `names` probe, `erase --names`
(needs `uv sync --group ner`). Runs on probe outputs only (the chunks the retrieval probe got
back, and generated answers), with spaCy NER, a different method from Find's variant rules. Its
second-identifier check is its own too (normalised email/phone/IBAN/customer ID, not Find's
matcher). The person's surname in a PERSON span plus a strong identifier in the same text
fails the run; the name alone is a warn, for human review. An answer that only repeats the
name from the question doesn't count.

Measured with `python -m benchmark names` (`benchmark/names_probe.py`): the tool erases all
50 people with no reviewer, then every flag of the last round is judged by the ground truth.

| | Count |
|---|---|
| Probe outputs checked | 1,750 |
| Requests failed by the names probe | 0 (Verify's other probes already leave no strong identifier) |
| Warns: the person really is still there | 73 (36 German, 37 English) |
| Warns: a namesake (decoy) | 13 |
| **False alarms** | **0** |
| **Real, and not on Find's review list at all** | **5** (3 nicknames, 2 surname-only) |

German is not noisier than English here, so the fail rule stays as designed (no fallback to
warn-only needed). The 5 are what the second method is for: mentions Find never saw, now in
front of a human. **Honest limits:** probe outputs only, so a mention the retrieval questions
don't pull back is not checked; the names come from Faker and the text from templates plus a
4B paraphraser, so real German text may be noisier. Re-measure on real data.

**Honest limits:** the names come from Faker and the documents from templates plus a 4B
paraphraser, so the German header false positives are partly a template artefact. The `md`
models were used to save memory; `lg` or a transformer model (`de_dep_news_trf`) would likely
do better on German, at about 10x the memory.

---

## 013 — Side copies: source files, query log and semantic cache; cache entries found by provenance

**Status:** Decided. Choice 1 (2026-11-26): the alternative, every cache hit is high. Choices 2
and 3 (2026-11-28): 2 is settled by 019 (spread by doc_id), 3 as built. Built in `src/erasure_proof/stores/` (`files.py`,
`query_log.py`, `semantic_cache.py`) and `find/__init__.py`. Measured with
`python -m benchmark side` (`benchmark/side_copies.py`, results in
`benchmark/results/side_copies.json`).

**What exists now:**
- **Source files:** a folder of `<doc_id>.txt`. No owner tag, so only content matching applies.
  Deleting a file is refused if its path would leave the folder.
- **Query log:** JSONL, one row per question, with the asker's `user_id` as the owner tag.
  Deletes rewrite the file atomically (temp file + `os.replace`).
- **Semantic cache:** its own Qdrant collection. Each entry stores `Q: …\nA: …` as its only text
  and the chunk IDs its answer was built from in `derived_from`.
- **Provenance in Find:** after scanning every store, a record whose `derived_from` includes a
  chunk that was hit gets a `derived` hit, with the best confidence of those sources. One level
  only.
- `erasure-proof ask` now logs every question and caches every answer, like a real deployment.
  `erasure-proof find` searches all four stores and hides matched text unless `--show-matches`.

**Benchmark (2,000 docs; 510 logged questions: 150 about people, 50 self-service, 10 about
decoys, 300 filler; one cache entry per question, top-3 sources; half the answers about a person
only say "this customer"):**

| Store | Ground truth | Recall high | Recall high + review | FP high | Review load |
|---|---|---|---|---|---|
| Source files | 350 | 71% | 97% | 0 | 96 |
| Query log | 200 | 44% | 100% (self-service 50/50, via owner tag) | 0 | 122 |
| Cache, text only | 940 | 4% | **17%** (derived 8/790) | 0 | 122 |
| Cache, with provenance | 940 | 24% | **85%** (derived 652/790) | 0 | 581 |
| Cache, provenance + all hits high (choice 1, built) | 940 | **85%** | 85% | 3 | **0** |

**What it shows:**
- Text matching alone misses almost all of the cache: 790 entries were built from a person's
  chunks, and the text names them in only 8. Provenance finds 652.
- **All 138 derived misses come from source chunks Find misses itself:** 125 from surname-only
  mentions and 13 from the nickname, which 008 leaves out on purpose. A few such documents are
  retrieved again and again by repeated filler questions. Provenance can't do better than Find
  on the sources, and the test suite checks exactly that.
- Self-service questions ("Why was I charged twice?") have no identifier in the text. Only the
  owner tag on the log row finds them.
- Zero wrong high-confidence hits in every store.

**Choices:**
1. **Decided 2026-11-26: every hit in the cache is high.** Was: confidence of a derived hit =
   the best confidence of its sources. An entry built
   from a name-only mention goes to review. *Alternative:* **any derived hit is high in the
   cache**, because dropping a cache entry loses nothing (the source still exists, the next
   question is answered fresh). That would move most of the 581 cache review items to high, at the cost
   of a rule that depends on the store type ("Erase acts on high hits only" stops being the whole
   story). **Chosen**, for the cache only: a store marks itself `lossless_delete = True` and
   Find raises every hit in it to high. The report will call these "invalidated", not "erased".
   *Result:* cache review load 581 → 0, high recall 24% → 85%. *Cost:* 3 high hits on entries
   about a namesake (questions like "What do we know about Fred Hernandez?" asked about the
   decoy). Dropping them means those questions get answered fresh, nothing is lost. The
   "0 wrong high hits" claim now holds for every store **except** the cache, and says so.
2. **Decided 2026-11-28, settled by 019.** **Source files have no owner tag** (built). A file whose only link to the person is the
   owner tag on its chunk lands in review. *Alternative:* link a file to its chunks by `doc_id`
   and inherit the chunk's confidence. That is the same "spread by doc_id" question as the
   chunking open question, so I'd decide it together with that in Phase 3.
3. **Decided 2026-11-28: as built.** **The `find` CLI hides matched text by default** (built). The operator already knows the
   person, but terminal scrollback and screenshots are copies too. `--show-matches` turns it on.

**Honest limits:** the cache answers are templates, not LLM output, so "half name the person"
is my choice, not a measurement. Follow-up questions with no identifier ("and the refund?"),
tied to a person only by a conversation ID, and caches keyed by user aren't modelled. Find over
the vector store and cache takes about 1.5 s per person (fuzzy matching dominates), fine for one
request and slow for a batch.

---

## 014 — Erase: delete what the person owns, redact what only mentions them

**Status:** Decided (2026-11-26). 1: ask a human, keep the redacted copy by default (built,
see 014.1). 2 and 3: accepted as recommended. 014.2: threshold 0.8.
Built in `src/erasure_proof/erase/` and
`src/erasure_proof/pipeline.py`.

**The rule, one action per record, in this order:**
1. Every hit is review, and no human approved it → **skip** (stays on the review list).
2. In a lossless store (the cache) → **invalidate** (013.1).
3. The person owns the document (an owner-tag hit on this `doc_id` in *any* store) →
   **delete**. This includes the source file with the same `doc_id`, even if its own text only
   had the name. That settles 013.2 the simple way.
4. A hit with no span (a derived hit) → **delete**.
5. Otherwise → **redact**: each matched span becomes a typed placeholder (`[NAME]`, `[EMAIL]`,
   `[PHONE]`, `[IBAN]`, `[ID]`), the chunk is **re-embedded** and overwritten under the same
   point ID. The old vector came from the text with the person in it, and embeddings can be
   turned back into text, so keeping it would keep the person.

`plan()` only reads hits, so `erasure-proof erase` without `--apply` shows exactly what would
happen. A redaction checks that each span still holds the matched text; if the record changed
since Find, it's skipped as "stale" and the next round tries again.

**Full-size numbers (2,000 docs, 50 requests, in-memory Qdrant, `python -m benchmark baseline`):**

| Strategy | Appearances leaked | Probe queries leaking | Namesake docs deleted | Mention docs deleted | Mention text kept |
|---|---|---|---|---|---|
| None | 350/350 (100%) | 128/150 (85%) | 0/5 | 0/150 | 100% |
| Naive | 200/350 (57%) | 100/150 (67%) | 0/5 | 0/150 | 100% |
| Keyword | 104/350 (30%) | 48/150 (32%) | **5/5** | 46/150 | 72% |
| **Tool, on its own** | 100/350 (29%) | 61/150 (41%) | **0/5** | **0/150** | 100% |
| **Tool + review** | **9/350 (3%)** | **4/150 (3%)** | **0/5** | **0/150** | 100% |

2.6 s per request. Every request passed Verify in one round. 96 review records for 50 people;
the (perfect) reviewer approved 91 and rejected the 5 namesakes.

**What it shows:**
- On its own, the tool leaks about as much as keyword (29% vs 30%), but costs nothing: no
  namesake touched, no meeting note deleted. The leaks are the name-only mentions it is *not
  allowed* to act on (009).
- With a human working through the review list (~2 records per request) it leaks 3%, and those
  9 are the surname-only and nickname mentions Find skips by design (008, 012).
- "Mention text kept: 100%" is partly by construction: it measures the text that isn't the
  person, and redaction only removes the person. Keyword's 72% is the real comparison.

**Choices (decided 2026-11-26):**
1. **Decided: ask, and keep if nobody decides.** A near-copy of the person's own document (a
   forwarded ticket) is redacted automatically, *and* goes on the review list with the question
   "delete the whole document?". If a human says yes, it's deleted; if nobody answers, the
   redacted copy is kept. *Was proposed:* redact with no question. **Delete when the person owns
   the document, redact otherwise** stays the base rule. *Alternative:* also
   delete near-duplicates (a forwarded copy of their ticket). Redacting a forward leaves the
   complaint text ("charged twice for the March invoice") with no identifier. That's probably not
   personal data any more, but a lawyer could disagree.
2. **Decided: typed placeholders** (built): the reader sees that an email was there. *Alternatives:*
   one `[REDACTED]` for everything (reveals less), or a stable pseudonym ("Customer A") so a
   document with two people still reads.
3. **Decided: both rows** (built): both rows, "tool on its own" and "tool + review"
   with a *perfect* reviewer taken from the ground truth. A real reviewer makes mistakes, so the
   3% is a best case. Say that next to the number.

### 014.1 — How the near-copy question is built

`erase.ask_near_copies()` runs after `plan()`. For every **redact** step in Qdrant it compares the
record's *old* vector (from before redaction) with the old vectors of the records being
**deleted** because the person owns them. Cosine ≥ `NEAR_COPY_THRESHOLD` (0.9) → a `Question`
("near-copy of d1#0, score 0.95. Redacted; delete the whole document?"). It works from vectors
only, never the text, so it doesn't need to know what a forward looks like.

- Dry run (`erasure-proof erase`) prints each question as an `ask` line.
- `erase_person(..., ask_delete=fn)`: each question is asked once; yes → the record is deleted.
  Without `ask_delete`, questions stay in `Run.open_questions` and the redacted copy is kept.
- Benchmark: `tool+review` answers from the ground truth (yes only for a real forward).

**Numbers (2,000 docs):** 49 questions, all 49 real forwards (no meeting note was ever asked
about). 1 of the 50 forwards was not asked: it scored 0.893. Leak numbers didn't change, because
redaction had already removed the person from those copies; the question is about the leftover
complaint text, which the benchmark doesn't count as a leak.

### 014.2 — Near-copy threshold: 0.8 (Decided 2026-11-26)

Max cosine to the person's own documents, measured on the 2,000-doc set (old vectors):

| Record | Count | Min | Median | Max |
|---|---|---|---|---|
| Forwarded copy | 50 | 0.893 | 0.955 | 0.976 |
| Meeting-note mention | 150 | 0.338 | 0.532 | 0.717 |

*Recommendation:* lower it to **0.8**. That catches all 50 forwards and still leaves a 0.08 gap
above the highest mention. A wrong "yes" costs nothing by itself, because a human still has to
answer it. *Alternative:* keep 0.9 (49/50, so the one missed forward is kept redacted, which is
the safe default anyway). *Caveat to say in an interview:* the gap is this large because the
synthetic forwards are near-verbatim copies. A real forward with a long reply on top would score
lower. The threshold is a constant, so it's easy to tune on real data.

**Result at 0.8 (re-run 2026-11-26):** 50 questions, all 50 real forwards. Leak numbers
unchanged (tool + review 3%).

---

## 015 — Verify: three probes, fail only on strong identifiers, max 3 rounds

**Status:** Decided. 2 on 2026-11-26; 1 and 3 on 2026-11-28 as recommended. Built in `src/erasure_proof/verify/`. Settles the Verify part
of 006.

| Probe | What it does | Fails when | Warns when |
|---|---|---|---|
| identifiers | Find again over every store | any high hit is left | (review hits are counted, not graded) |
| similarity | old vectors of every deleted/redacted chunk as queries, top-5 | never | an untouched chunk scores ≥ 0.9: a likely copy Find missed |
| retrieval | "Fred Hernandez", "What do we know about…?" (EN and DE), the email; top-5 chunks, and the answer if `--answers` | a strong identifier comes back | only a name form comes back (could be the namesake) |

The run is **complete** when no probe fails. Otherwise it goes back to Find and Erase, up to 3
rounds, then stops as **incomplete** for a human. Probe details are chunk IDs and rule names,
never text, so they can go into the Phase 4 report as they are.

**Honest limit:** identifiers and retrieval use Find's own matcher, so they can't see what Find
can't see. The similarity probe is the one check that doesn't depend on matching text, and the
benchmark's ground truth (006) stays the real measure.

**Your choices:**
1. **Decided 2026-11-28: warn only.** **Similarity only warns, never fails.** A redacted near-copy is *supposed* to be close.
   Failing on it would block every run with a forwarded ticket. *Alternative:* fail when the close
   chunk still has the person's name.
2. **Decided (2026-11-26): keep 0.9 for now.** A guess. Measure it next: how many warns per request, and how many of those
   are real missed copies.
3. **Decided 2026-11-28: off by default; on in the benchmark, `--answers` documented in the
   README.** **The answer check is off by default**, because gemma3:4b once said "I don't know" while the
   data was retrievable. 007 is now decided (llama3.1:8b), so the question is only whether to
   turn it on by default: it adds roughly 4 answers x 6 s = ~25 s per request.

---

## 016 — Erase across the side copies: measured per store; name-only questions stay in review

**Status:** Decided (2026-11-27): choices 1, 2 and 3 as recommended. Option 1(a), using the
session to promote a name-only question, is the planned improvement once the log has a session
ID. Built in `benchmark/side_erase.py`, run with
`python -m benchmark side-erase`.

Full-size dataset (2000 docs, 50 people, 5 decoys, seed 7), in-memory Qdrant. Each strategy runs
over the vector DB **and** the source files, query log and semantic cache, and each store is
scored on its own ground truth (006).

| Strategy | Qdrant | Source files | Query log | Cache | Namesake records touched | All stores |
|---|---|---|---|---|---|---|
| None | 350/350 (100%) | 350/350 (100%) | 200/200 (100%) | 940/940 (100%) | 0/33 | 1840/1840 (100%) |
| Naive (owner tag, every store) | 200/350 (57%) | 350/350 (100%) | 150/200 (75%) | 940/940 (100%) | 0/33 | 1640/1840 (89%) |
| Keyword (name/email, every store) | 104/350 (30%) | 104/350 (30%) | 77/200 (38%) | 727/940 (77%) | 31/33 | 1012/1840 (55%) |
| Tool | 100/350 (29%) | 100/350 (29%) | 113/200 (56%) | **0/940 (0%)** | 13/33, all cache | **313/1840 (17%)** |
| Tool + perfect review | 9/350 (3%) | 9/350 (3%) | 1/200 (0%) | 0/940 (0%) | 13/33, all cache | **19/1840 (1%)** |

Tool: all 50 requests complete in 1 round, ~6 s each (~19 s with review).

**What it shows:**
- **The cache is where the baselines fail.** 690 of keyword's 727 cache leaks are derived
  entries, answers built from the person's chunks that never name them. Only provenance (013)
  finds them, and invalidating them is free (lossless).
- **Source files follow the chunks exactly**, because owned documents are deleted everywhere
  (`extend_to_documents`). Without that, every re-index would bring the person back.
- **The query log is the one store where keyword beats the tool** (77 vs 113 leaks). All 113 are
  "about" questions that name the person but have no strong identifier ("What do we know
  about Fred Hernandez?"). Under 009 those go to review, so Erase leaves them. Keyword deletes
  them, along with all 10 of the namesakes' questions.
- **Namesakes:** outside the cache the tool touches 0 namesake records (keyword: 20). Its 13 in
  the cache are cache misses, nothing lost.
- What remains after review is surname-only and nickname mentions (8 + 1, same as the vector DB)
  and one typo'd question.

**Generous baselines:** naive and keyword here run over every store. A typical naive deletion
only touches the vector DB (the `baseline` command), so the real gap is wider.

**Your choices:**
1. **Name-only questions in the query log stay in review (009 unchanged).** Recommended. A logged
   question has no surrounding text to tell the person from a namesake, so the risk of deleting
   someone else's question is the same as in a document. *Alternatives:* (a) treat a name-only
   question as high when the asker's session also has a high hit, which needs a session ID
   the log doesn't have yet; (b) delete every log row matching the full name, which is
   keyword's behaviour: fewer leaks, 10/10 namesake questions lost.
2. **Leak rules per store** (`leaks()` in `side_erase.py`): a cache entry leaks while it exists
   at all; a query-log row leaks while it holds the surface *or* the owner tag. The alternative
   for the cache is to check the text only, which would score derived entries as clean and hide
   the 690.
3. **Report "All stores" as one headline number** (17% vs 55%). Each appearance counts once per
   store, so one person mentioned in a document counts in Qdrant *and* in files. That's
   deliberate (each copy is a separate place to leak from), but say so whenever the number is
   quoted.

---

## 017 — Physical deletion: compact after every erasure; report what compaction can't reach

**Status:** Decided (2026-11-28): 1 and 3 as built; 2 as built plus (a), the README recommends
a small `wal_capacity_mb`. Built in `QdrantStore.compact()` / `snapshots()`
(`stores/qdrant.py`, also on the semantic cache) and `pipeline.py`. Measured with
`python -m benchmark physical` (`benchmark/physical.py`, results in
`benchmark/results/physical.json`). Settles the open question "does Qdrant's delete physically
remove data?".

**The experiment** (Qdrant v1.20.2 in Docker, storage mounted on the host): a fresh collection of
2,000 points plus one canary point with a random text and a random vector. Every file of the
collection is searched for the canary's bytes at each stage. A positive control comes first: the
bytes must be found *before* the delete, or a later "not found" proves nothing.

| Stage | Segment files (text + vector) | Write-ahead log (text) |
|---|---|---|
| Before delete (control) | present | present |
| Right after `delete` | **still present** | present |
| After a flush | **still present** | present |
| After the tool's `compact()` | gone | **still present** |
| After 70 × 500 later point writes (WAL rotated) | gone | gone |
| A snapshot taken before the delete | present | present |

End to end on the 2,000-document dataset: after `erase_person` with compaction, the erased
person's email is in no segment file. The full name is left in exactly the 3 chunks on the review
list, which is correct (a human still has to decide them).

**What it means:** a Qdrant delete only marks the point as deleted. The bytes stay until the vacuum
optimizer rewrites the segment, and by default that needs 20% of a segment deleted (one person
rarely is). The WAL keeps the original insert request until about 32 MB of later writes rotate it
out, and snapshots are copies that no delete touches.

**Your choices:**
1. **Compact after every erasure, by default** (built). `compact()` lowers the vacuum thresholds,
   waits for the optimizer, and restores the collection's own settings. It runs for every store
   the run changed. A redaction counts, because an overwrite leaves the old version behind like
   a delete. Cost: segment rewrites on the server, seconds for this dataset. *Alternative:* leave
   it to Qdrant's own schedule and only report "logically deleted".
2. **The WAL is reported, not forced.** The run prints that the original write stays in the WAL
   until about `wal_capacity_mb` (32 MB) of later writes. *Alternatives:* (a) recommend a small
   `wal_capacity_mb` in the README, so rotation is quick; (b) rebuild the collection (copy every
   live point into a new one, delete the old directory). (b) is the only complete purge, but it
   re-writes everything for one person.
3. **Snapshots are listed, never deleted.** The run lists every snapshot that exists. Deleting
   backups is the operator's call, and some are kept for legal reasons. The deletion report
   (Phase 4) should say which snapshots predate the erasure.

**Honest limits:** below Qdrant's files, the filesystem and the SSD can still hold freed blocks.
That is out of scope, and it's the same for every database. The vector never showed up in the
WAL in a form we could match, so the WAL result rests on the text needle.

---

## 018 — Re-ingestion: screen every upload against a hashed suppression list

**Status:** Decided (2026-11-28): 1, 2 and 4 as built; 3 decided 2026-11-29 in 005, point 2
(separate key in the company's secret store, versioned; built). Built in `src/erasure_proof/suppress.py`, `ingest.add()`, and
the CLI (`index` screens; `erase --apply` adds the person to the list). Measured with
`python -m benchmark reingest` (`benchmark/reingest.py`). Settles the open question "stopping
re-ingested documents from bringing the person back".

**The gate** applies Erase's rules (014) *before* indexing: tagged with an erased person's
customer ID → blocked; a strong identifier → the mentions are redacted, the rest is indexed; a
name only → indexed unchanged and listed for review (009). It uses Find's own confidence rule
(`find.hits_for`), so the two can't drift apart.

**The benchmark:** all 50 people erased, then the whole dataset is uploaded again, three ways.

| Re-upload | No gate | Doc-hash block-list | Plain gate | Hashed gate |
|---|---|---|---|---|
| Identical, owner tags kept | 350/350 (100%) | 0/350 (0%) | 100/350 (29%) | 100/350 (29%) |
| One line added, tags kept | 350/350 (100%) | **350/350 (100%)** | 100/350 (29%) | 100/350 (29%) |
| One line added, no tags (raw files) | 350/350 (100%) | **350/350 (100%)** | 100/350 (29%) | 100/350 (29%) |

Both gates: 0 namesake documents and 0 unrelated documents changed. The 100 that come back are
all name-only mentions (surname only, nickname, typo and plain names without a strong
identifier). They're the same ones Erase leaves for review, and the gate lists them for a human
too. Review list: 96 documents (plain), 85 (hashed). Time for 2,000 documents × 50 people:
plain ~65 s, hashed ~3.5 s.

**What it shows:** a hash block-list is perfect for byte-identical copies and useless after a
one-line edit. The gate doesn't care about edits.

**Why keeping a suppression list is justified:** to keep honouring an erasure, the controller
has to recognise the person when their data arrives again. GDPR Art. 17 and 5(1)(c) (data
minimisation) together mean keeping the least that does that job. ICO guidance on suppression
lists for direct marketing takes the same line: a minimal list of people who must not be
contacted again is legitimate (from memory: find and cite the exact ICO page before the README
quotes it). The list holds no document content, only what identifies the person.

**Your choices:**
1. **Hashed, not plain** (built as the default). The list holds only keyed HMAC-SHA256 tokens of
   the normalised identifiers. The key sits in a separate file (`suppression.key`, git-ignored).
   Nobody can read the list, or test a guess against it, without the key. Same leak numbers as
   plain. Cost: the 11 typo'd name mentions don't reach the review list, since a hash has no
   "one letter off". They are name-only, so they'd never be erased automatically anyway. It is
   also about 20× faster, and it doesn't slow down as the list grows. *Alternative:* plain
   profiles, with typo matching, but the list becomes a readable register of who asked to be
   erased.
2. **Redact at the gate, the same as Erase.** A raw re-upload of an owned ticket (no owner tag)
   is redacted, not blocked, exactly as Erase would treat a mention. *Alternative:* block any
   document with a strong identifier. Simpler, but a meeting note that mentions the person
   would be lost entirely.
3. **Where the key lives.** Built: beside the list, the simple default. Recommended for a real
   deployment: a secrets manager or the DPO, so the people who can read the list can't use it.
   This links to 005 (2b/2c), so decide the two together in Phase 4.
4. **`erase --apply` adds the person to the list automatically** (`--no-suppress` to skip).
   *Alternative:* a separate `suppress` command. An erasure that can quietly undo itself on the
   next sync isn't finished, so automatic is the safer default.

**Honest limits:** the hashed gate extracts candidates (emails, phone numbers, IBANs, runs of 2–5
words) with patterns, so an unusual format it doesn't extract can't match. The gate only covers
what goes through `index`/`add`; a file copied into the source folder by hand isn't screened
until it's indexed.

---

## 019 — "Nearby" means the same document: spread confidence by doc_id

**Status:** Decided (2026-11-28). Built in `find.spread_by_document()` (`find/__init__.py`), used
by Find and by the ingestion gate (`suppress.screen`, per person). Paragraph chunking for
measuring: `ingest.to_chunks(split="paragraph")`. Measured with `python -m benchmark long-docs`
(`benchmark/long_docs.py`, results in `benchmark/results/long_docs.json`). Settles the open
question on long documents and 013.2.

**The rule:** when any chunk of a document has a high hit (a strong identifier or the owner tag),
every review hit in the other chunks of that document, in any store with the same doc_id, is
raised to high and marked `spread=True`. Rule 009's reasoning, carried one level up: the email in
the header says which of two namesakes the whole document is about, not only its own paragraph.
Derived hits (cache entries) are never anchors. The gate spreads per person, so one person's email
never raises another person's name.

**The benchmark:** each of the 50 people gets three long documents of four paragraphs, one chunk
per paragraph: header (full name + email), name only ("Mr. X"), pronoun only ("He was charged
twice…"), neutral (order and shipping). The documents: their own ticket with owner tags, the same
ticket uploaded without tags, a meeting note that mentions them. Controls: a long ticket per
decoy (a namesake with their own email) and 200 staff-only filler notes. Ground truth per chunk.

| Chunk (identifiable / still stored, of 50) | Chunk only | Spread by doc_id |
|---|---|---|
| Own ticket, tagged: all four chunks | 0 / 0 | 0 / 0 |
| Raw ticket (no tags): name chunk | **50 / 50** | **0 / 50** (redacted) |
| Raw ticket: pronoun and neutral chunks | 0 / 50 | 0 / 50 |
| Meeting note: name chunk | **50 / 50** | **0 / 50** (redacted) |
| Meeting note: pronoun and neutral chunks | 0 / 50 | 0 / 50 |
| Probe queries returning an identifying chunk | **71 / 150** | **0 / 150** |
| Review load (chunks) | 110 | 10 (the decoys' tickets) |
| Decoy and filler chunks changed | 0 | 0 |
| Verify passed | **0 / 50** (catches it) | 50 / 50 |

**With gender (2026-11-29).** A fourth document per person: their untagged ticket where one
paragraph is about a relative, named only by the other salutation ("Mrs. Hernandez also called;
the joint account is in both names"). The table above was measured before it was added.

| | Chunk only | Spread, no gender | Spread + gender |
|---|---|---|---|
| Person's own salutation left in the family ticket | 50 / 50 | 50 / 50 | **0 / 50** |
| Relative's salutation redacted | 0 / 50 | 0 / 50 | **0 / 50** (in review) |
| Probe queries returning an identifying chunk (all docs) | 71 / 150 | 14 / 150 | **0 / 150** |
| Review load (chunks) | 210 | 110 | 60 (50 relatives, 10 decoys) |
| Verify passed | 0 / 50 | 50 / 50 | 50 / 50 |

Without gender, the family ticket has both "Mr." and "Mrs. Hernandez", so the mixed rule keeps
both in review: safe, but Fred's own mention stays and 14 probe queries still find it. With
gender, Fred's is redacted and the relative's goes to a human.

The main dataset (one chunk per document) is unchanged: Find 71% high / 97% with review,
0 wrong high hits, review load 96, the same as before.

**What it shows:**
- Without spreading, the name-only paragraph of every long document survives, and nearly half of
  the probe queries still pull it back. Spreading takes both to zero, with no namesake touched.
- **Once the header is redacted, the anchor is gone.** The leftover "Mr. X" is then only a
  name, and a fresh Find or Verify sees a namesake. In the first version Verify passed in both
  rows. Fixed after code review (2026-11-28): the pipeline remembers the anchored doc_ids
  across rounds and hands them to Find and Verify (`anchors=`). Now Verify fails all 50
  requests when Find doesn't spread, and a sibling missed in round 1 is still raised in round 2.
  The anchors are doc_ids only, no personal data.
- The tagged ticket was already fully deleted before 019: every chunk carries the owner tag, and
  `extend_to_documents` takes the rest of the document.

**Your choices (decided as recommended):**
1. **Spread across every chunk of the document, in every store.** *Alternative:* a character
   window around the strong identifier. A window would need a size, and a semantic chunker moves
   the header arbitrarily far from the body.
2. **Raise to high, don't delete the document.** A note that mentions the person keeps its
   other paragraphs. *Alternative:* delete every chunk of any document with a high hit. Simpler,
   and it would also remove the pronoun chunk, but it deletes meeting notes for one mention (the
   collateral damage 014 avoids).
3. **The pronoun residue is accepted and documented.** In a raw ticket without tags, "She was
   charged twice and wants the second payment refunded" stays. After the redaction nothing in
   that document links it to the person, and no probe query retrieves it. The README says so.

**Namesakes in the same document (added after code review, 2026-11-28):** if a document uses
both "Mr. Hernandez" and "Mrs. Hernandez", two people share the surname, so none of its
salutation-only hits are spread: they stay in review for a human. Full-name and initial hits
are still spread, because they carry the first name.

**Honest limits:**
- Without a gender in the request, a lone "Mrs. Hernandez" next to Fred's email is still
  raised. With it (008, changed 2026-11-29), it goes to review. A namesake named by full name
  in another paragraph is raised either way. The dataset doesn't contain one, and the step is
  in the report.
- The ingestion gate spreads only within one upload call. A body paragraph uploaded without
  its header is listed for review, not redacted.
- Pronoun chunks of an untagged document are only de-linked, not deleted. If another copy of the
  ticket with the header survives somewhere Find can't see, the link is back.
- The long documents are templates, and the paragraph splitter is the simplest chunker. A
  semantic chunker changes where chunks start and end, not the rule.

---

## 020 — Ask a person before `erase --apply`; never ask a script

**Status:** Decided by the user (2026-12-08): option (c), ask only at a terminal, as built.
Built in `cli.erase_cmd` (`_interactive()`), tested in `tests/test_cli_friendly.py`.

**The question:** `erase --apply` deletes and redacts records and then writes a closed report.
There is no undo. Should the CLI ask before it does that, and if it asks, when?

**What is built:**
1. **Asked only at a terminal.** When stdin and stdout are both a terminal, `--apply` first
   prints the same plan as the dry run, then asks `Erase this now, under ticket DSR-…? [y/N]`.
   The default is No. Answering No prints "Cancelled: nothing changed." and exits 1.
2. **Never asked when piped or scripted.** No terminal means no question: CI, cron, the demo
   script and the tests behave exactly as before. `--yes` / `-y` skips the question at a
   terminal too.
3. **A missing `--ticket` is asked for at a terminal.** A script without `--ticket` still gets the
   error. That's the old behaviour, because a report needs the ticket (005).
4. **Every check runs before the question.** The ticket, Ollama (`--answers`) and spaCy
   (`--names`) are checked first, so a "yes" can't be followed by a failure halfway.

**Options considered:**
- (a) Never ask (the old behaviour). `--apply` is already an explicit flag, and a dry run is
  the default. But it's easy to re-run a command from shell history with `--apply` still on it.
- (b) Always ask, and need `--yes` in scripts. This is the safest, but it breaks every existing
  script and CI job that runs `--apply`.
- (c) **Ask only at a terminal (built, recommended).** The person who can make the slip gets
  the question, and automation is unchanged. The cost: the same command acts differently at a
  terminal and in a pipe, and the `--help` text has to say so (it does).

**Cost:** Find runs twice at a terminal: once for the plan shown, once inside the erasure.
That takes seconds, and the second Find is what gets acted on, so a record that changes in
between is still handled (the "stale" retry in 014).

**Not built:** answering the near-copy question ("delete the whole document?", 014.1)
interactively. `erase_person` already takes an `ask_delete` callback, so it could be wired to a
prompt later. For now, near-copies keep the redacted copy, as decided in 014.1.

---

## 021 — Hardening after the attack report (2026-12-08)

**Status:** Decided by the user (2026-12-08): limits kept as built. All built and tested (`tests/test_attack.py`, 31 tests).
Waiting for the user's decision on the numbered choices.

**Why:** an adversarial agent broke the tool eight ways. The worst: `--email ""` made every
record "the person", and `erase --apply` redacted all 50 of 50 records. A script that builds
the command from a CRM row with an empty column would do exactly this.

**Choices built (each is a default you can change):**

1. **Junk identifiers are rejected in `Profile`.** Every value is cleaned first (NFC, zero-width
   characters removed, outer spaces stripped). A name part needs a letter. An email needs
   `x@y.z`, a phone 6 or more digits, a customer ID 3 or more characters, and an IBAN the
   IBAN shape. Alternative: drop bad values silently and go on. Rejected, because the caller
   should know their input was broken.
2. **A second net: `erase --apply` refuses a plan that touches more than 20% of the vector
   store and more than 10 records** (`--max-share`, default 0.2). The dry run shows the same
   warning. The floor of 10 records keeps small test stores working. Alternative: an
   absolute cap. Rejected, because it doesn't scale with the store.
3. **The report never holds a point ID for a scrubbed chunk ID.** `point_id` is a uuid5 under
   a namespace that's public in the code, so for a chunk ID containing an email it's a
   recomputable hash of that email. That broke 005's "no hashes of identifiers". The keyed
   `id-hmac:` chunk ID still lets the company find the record. Alternative: a keyed point
   ID. Not needed, since it would duplicate what the chunk ID already gives.
4. **What can't be read is listed, and the run is then incomplete.** Source folders: every
   common text format is read (`.txt .md .csv .json .html .eml …`), UTF-8 with a Latin-1
   fallback, and each file is written back in its own encoding. Symlinks are never followed.
   Everything else goes to a `not_scanned` gap with its path (scrubbed), and `complete` is
   false: a file nobody looked at can't be called clean. Alternative: skip quietly, which is
   the old behaviour that let a `.md` file survive while the report said complete.
5. **Phones: the country comes from the number.** `+44 …` and `0044 …` are read exactly
   (calling codes are prefix-free). A national number (`0151 …`) is still taken as German,
   and only German numbers get national variants. Brackets are allowed:
   `(0151) 2215279`, `+49 (151) …`. **Key compatibility:** German keys stay national numbers,
   so existing suppression entries still match. Other countries key as code + number, which
   is what `+44 …` already gave.
6. **Matching runs on NFC text without zero-width characters,** with spans mapped back to the
   original, so a redaction removes exactly the original characters (the invisible ones
   included). Done in Find, the suppression gate and the names probe's identifier check.
7. **The query log can't crash a run or lose a question.** A line that isn't a JSON row is
   still a record: its raw text is scanned and can be deleted or redacted. Appends and
   rewrites share a lock file (`<log>.lock`). A writer that ignores the lock is still covered:
   lines appended during a rewrite are carried over. Only an append in the last instant
   before the file swap could be lost, and the README says so.
8. **`verify-report` never crashes on a malformed file:** it reports it as invalid.

**Unchanged by all this:** the Find benchmark's results are byte-identical (97% recall, 0
false positives at high). The suite went from 160 to 191 tests.

---

## 022 — Fixing docs/FINDINGS.md, test-first

**Status:** Decided by the user (2026-12-08 and 2026-12-09); everything built. Was "partly decided" while items were open. One section per finding as it's fixed;
each fix has a failing test first, in `tests/test_findings.py`.

**The user's decisions (2026-12-08):**

| Item | Decision | Built? |
|---|---|---|
| E1 nothing found | As built (refuse a script, ask a person, `--yes` writes it), **with the wording "Search completed: nothing found."** | Built (`cli.NOTHING_FOUND`) |
| E2 exit code 2 | Yes: 2 = data erased but the report file failed | Built |
| E12–E14 encodings | Yes: escapes decoded in every text, quoted-printable included | Built |
| E26 key ID | Yes | Built |
| T2 operator | `getuser()@hostname` in the report header, overridable with `--operator` | Built |
| T3 anchoring | In v0.2 (OpenTimestamps); the limit is stated now | README Limits |
| F3 order | Add the suppression entry **before** applying | Built |
| E16 unblock | Yes: a way to lift a suppression, tied to a ticket, with its own report | Built (`lift-suppression`) |
| E27 request date | Yes, optional `--received YYYY-MM-DD`; the report shows days used | Built |
| 021 limits | **Keep** as built: 6 phone digits, 3-character customer IDs, 20% / 10-record guard | Built |
| E3 phone without area code | **Option C: accept it and warn** ("can't match anything written with an area code"), not refuse. Claude recommended A (refuse); the user chose C. The run then ends in E1's "nothing found" flow if nothing matches | Built (`Profile.warnings`) |

**Decided later the same day:** E21 **as built**: `index` and `erase --apply` share the
suppression list's lock for the whole command (Claude's recommendation over re-screening
before the write, which only narrows the race). E11 **as built**: at most 100 identifiers of
one kind per request.

T12 **decided** (Claude's recommendation): `SuppressionList.add` refuses `mode="plain"`, so the
list never holds a readable profile. A leaked list would otherwise name exactly the people who
asked to be forgotten. The cost: typo-tolerant blocking is gone, since hashes only match
exactly. Plain entries already in a list are still read and keep blocking, and the
benchmark's plain comparison builds `ProfileGate`s in memory. Built test-first
(`test_T12_*`); 268 tests pass.

Nothing in 022 is open now.

### B1 — A question split in two by the query-log rewrite

**Problem** (a bug I added in 021): the rewrite carries over lines appended after its snapshot,
by reading the file from the snapshot's length. If another program was halfway through writing
a line when the snapshot was taken, that line came back as two broken records.

**Built:** the snapshot ends at its last newline. A cut-off line is read again with the tail,
once the writer has finished it. A last line that is complete but has no newline is still kept
(it's read with the tail). Two tests: the reproduced split, and the unterminated last line. The
second was checked by breaking the tail handling on purpose: it fails, so it guards the edge.
No choice for you here: there's one correct behaviour.

### E1 — "Nothing found" is not an erasure

**Problem:** a typo in the email (`fred.hernadez@…`) matched nothing, and the run closed as
**COMPLETE**. The confirmation would tell the person and the DPO they were erased while every
record about them was still there. Found by edge-case enumeration (P0) and the threat model
(false attestation).

**Built:**
1. `Run.nothing_found`: no round had anything to delete or redact. Such a run is never
   `complete`.
2. The report's close entry gains `status`: `complete`, `incomplete` or `nothing_found`.
   `complete` stays for old readers. A `nothing_found` gap tells the reader to check the
   identifiers before confirming anything.
3. `erase --apply` with an empty plan: **a script is refused** (exit 1, no report), **a terminal
   is asked** "Write a 'nothing found' report anyway? [y/N]", and **`--yes` writes it**. The dry
   run already says "Nothing found" with the same hint.

**Options considered:**
- (a) Write the report quietly, marked `nothing_found`. It's honest, but a script would still
  produce a closed report from a typo, and someone may forward it unread.
- (b) **Refuse unless confirmed (built, recommended).** A typo stops the run. A deliberate "we
  hold nothing on this person" answer (which Art. 15/17 requests do get) takes one `--yes`.
- (c) Always refuse. Then the company can't document a true "we hold nothing" answer.

**Why "found" means a delete or redact step:** name-only review hits don't count. They're left
for a human and nothing is erased, so a run with only those is still "nothing found" (erased).
The report lists them as `review_pending`, so they aren't hidden.

### E2 (+F6) — The report can't be lost after the erasure

**Problem:** the report was written only after the erasure, unguarded. With a report folder
that couldn't be written, or a full disk, the run redacted the records and *then* crashed.
That left data erased, no report and no root hash. A write cut off halfway left a partial file
that also blocked its report ID for good.

**Built:**
1. **Pre-flight:** `report.check_writable(report_dir)` runs with the other checks, before
   anything is deleted. A folder that can't be created or written stops the run with nothing
   changed.
2. **Atomic write:** the report goes to `<id>.jsonl.tmp` (fsynced), then is hard-linked into
   place. `os.link` refuses to replace an existing file, so a closed report is still never
   overwritten. Where hard links don't exist (FAT/exFAT, some network shares), it checks no
   report has that name, then moves the file. A failure leaves no partial file and no
   temporary file.
3. **Fallback:** if the write still fails after the erasure (the disk filled meanwhile), the
   CLI prints the root hash and every report line to stderr and **exits 2**, which means
   partial: erased, but no report file. The operator can save the lines as the report; they
   verify like any report.

**Choice for you:** exit code **2 = "erased but not fully recorded"** is new. It's the first
part of F16 (telling a safe failure from a partial one). Today a refused report (identifiers
found in it) still exits 1 after an erasure; F16 will make that 2 as well. Alternative: one
exit code for every failure, which is simpler but leaves a script unable to tell "nothing
happened" from "data is gone but undocumented".

### F1 — A failed redaction must never destroy the original file

**Problem:** redacting a source file opened it with `"w"`, which empties the file before the
new text is written. Any failure partway (a full disk, a crash, an encoding error) left the
company's original document at 0 bytes, non-personal content included. Reproduced: a Latin-1
file plus an unencodable character came out as `b''`.

**Built:** `SourceFileStore.replace_chunks` writes `.<name>.erasure-tmp` beside the file,
fsyncs it, and swaps it in with `os.replace` (atomic on one filesystem). On any failure the
temporary file is removed and the original is untouched.

**Known side effects (recorded, not hidden):**
- If the process is killed between the write and the swap, a `.…erasure-tmp` file stays. It
  holds only redacted text. The next run lists it as not scanned and marks itself incomplete,
  so it's visible.
- On Linux/macOS the swapped-in file gets default permissions, not the original's
  (FINDINGS B8, open: it needs a test that runs on POSIX).

No choice for you here: there's no safe alternative to writing beside the file and swapping.

### F2 — Load the embedding model before the first delete

**Problem:** the model loads lazily, on its first use. In `erase` that first use is re-embedding
redacted records, which `apply` does *after* its deletes. Offline or out of memory, the run
stopped there: reproduced on the test dataset, 3 of 50 records deleted, nothing redacted, no
report, and a raw traceback.

**Built:** `erase_person` embeds one short string before Find (`pipeline._load_model`). A
failure becomes one line, "The embedding model could not be loaded (…). Nothing was changed.",
exit code 1, no report. Two tests: the library raises with the store untouched, and the CLI
prints the line with no traceback and no report file. Cost: one tiny embed per run; the model
would be loaded anyway.

No choice for you here: the model is needed later in every run with a redaction, so checking it
first only moves the failure to where it is safe.

### F4 — A compaction timeout after the erasure becomes a gap

**Problem:** compaction runs last, after every delete and redaction. If Qdrant's optimizer
hasn't finished within 300 s, `_wait_until_optimized` raised `TimeoutError`. That escaped
`erase_person`, so an erasure that had already happened got no report, just a traceback.

**Built:** `pipeline._compact` catches the `TimeoutError` for that store and records
`physical: compaction not confirmed: … check later that the collection's status is green` in
the run. The report lists it as a `physical` gap, the CLI prints it on the `disk` line, and
snapshots are still listed. The vacuum thresholds are still put back (the existing `finally`).
Two tests: the library returns a run with the gap and the snapshot list, and the CLI exits 0
with the report file written and no traceback.

**Decided (2026-12-09, user took Claude's recommendation): the timeout does not make the run "incomplete".** Status comes from Verify (nothing
retrievable), and physical deletion is already reported as a gap even when it succeeds (the WAL
line). The optimizer keeps going after the timeout and almost always finishes. The other option:
count an unconfirmed compaction as incomplete, so the DPO doesn't confirm to the person until
someone has checked the collection is green. That's stricter, but every slow server would then
produce "incomplete" reports with nothing a re-run could fix (a re-run finds nothing, so it
doesn't compact). Rejected for that reason.

### E20, E24 + F17, E29 + T5 — Concurrency, temporal and permissions sections closed

**E20 (two erasures appending at once).** Already prevented: since E21 every `erase` holds the
suppression list's lock for the whole command, so a second run waits, then fails with "running",
having appended nothing. `test_E20_*` pins it; with the lock line removed the test fails
(mutation-checked). Library callers of `SuppressionList.add` hold the lock themselves, as for
`lift`. No change to the code.

**T5 / E29 (key file permissions).** Built: the first key file was already created 0600 (E19);
a rotation now writes its temporary file 0600 too (it used `write_text`, so the default mode).
Reading a key file that group or others can read raises: "run `chmod 600 <path>`, or keep the
keys in ERASURE_PROOF_SUPPRESSION_KEYS". POSIX only: Windows reports 0o666 for every writable
file, so there the check is skipped (ACLs are the Windows control). Keys from the environment
skip it. Tests: the refusal (forced on, so it runs on Windows too), the environment bypass, and a
POSIX-only test that a rotated file stays private. That last one is skipped on Windows and first
runs in CI on Linux.

**Decided (2026-12-09, user took Claude's recommendation): refuse, don't warn.** Key files made by v0.1.0 got the default mode (usually 0644),
so after the upgrade every `erase` and `index` stops until `chmod 600` is run once (the message
and README say so). The other option, a warning, keeps old setups running, but a warning in a
nightly `index` log is one nobody reads, and the leak is exactly the people who asked to be
forgotten.

**E24 + F17 (an interrupted run leaves no trace).** Built: just before its first change (the
suppression entry), `erase` writes `<report_dir>/<hash of ticket>.inprogress` (ticket, start
time, operator; no personal data). The report removes it once written. If the run dies, it
stays. A re-run with the same ticket prints "Resuming an interrupted run…", and its report header
gets `resumes_interrupted_run: {started, operator}`. An earlier journal is never overwritten, so
the earliest start is kept. A journal for another ticket is left alone. Recovery is still
"run it again" (F3, idempotent); nothing is replayed from the journal. Four tests.

Found while building it: the F2 model check ran inside `erase_person`, after the journal, so a
model that couldn't load left a journal for a run that had changed nothing. The CLI now loads
the model before the journal (`pipeline.load_model`, renamed from `_load_model`).

**Decided (2026-12-09, user took Claude's proposal): a resumed run that finds nothing closes
as complete, if the earlier run had changed something.** If the interrupted run had already
erased everything, the re-run finds nothing. Before, E1's gate then asked for `--yes` (or
refused in a script) and the report said `nothing_found` ("don't confirm an erasure"), which
was wrong: the person was erased, just by the run before.

Built with one guard Claude added when explaining it: the journal records `changed: true` just
before the first record changes (`erase_person(before_change=…)`, called once, never when
nothing is found). Only then does a re-run skip E1's gate and set `Run.resumes_erasure`, so
"nothing found" becomes complete once Verify passes. A run that died *before* changing anything
proves nothing, so a mistyped email on its re-run still hits E1's gate. Five tests, including
that one; the completion rule is mutation-checked.

### T1 — Authenticate to Qdrant; doctor flags an open one

**Problem:** `QdrantStore.connect` passed only a URL, so the tool couldn't talk to a Qdrant with
an API key, which pushes deployments toward an open one. Anyone who can reach an open Qdrant can
read every document, or re-insert an erased person after the report is closed.

**Built:** with `QDRANT_API_KEY` set, `connect` passes it to `QdrantClient(api_key=…)`, so every
command and the benchmark send it. `doctor` has a new "Qdrant security" check: ok for in-memory
and localhost; a **warning** for a remote Qdrant without a key ("anyone who can reach it can
read every document…"), and for a key sent over plain `http://` ("can be read off the network";
use https). Tests: the key is passed, no key without the variable, and 7 URL/key cases for
doctor.

**Decided (2026-12-09, user took Claude's recommendation), two changes from what FINDINGS suggested:**
1. **No `--qdrant-api-key` flag, the environment only.** A flag puts the secret in shell
   history, in `ps` output and in CI logs; the content key and suppression keys already come
   from the environment the same way. Cost: one more variable to set.
2. **doctor warns, it doesn't fail.** A Qdrant on a private Docker network (`http://qdrant:6333`)
   is common and can be acceptable, and doctor can't see the network. A failure there would be
   ignored once and then forever. The other option, fail, is stricter for a real internet-facing
   server.

### F8 — Retry a dropped Qdrant connection instead of stopping halfway

**Problem:** a lost connection, a timeout or a restarting Qdrant during a large delete or scroll
raised straight out of the run: part erased, no report.

**Built:** every data call in `QdrantStore` (scroll, count, query, retrieve, upsert, delete by
ID and by owner) goes through `_retry`: 3 tries, waits of about 0.5 s then 1 s with jitter
(0.5–1×), on transport errors (`ResponseHandlingException`: no answer at all) and on 429, 502,
503 and 504. Anything else (a 400, a 404, a bug) is raised at once. All of these calls are safe
to repeat: point IDs are fixed (uuid5 of the chunk ID), deletes are by ID or filter, and a scroll
page is fetched again from the same offset. If Qdrant stays down, the run still stops, and the
E24 journal makes the re-run's report say it resumed. The semantic cache uses the same store
class, so it gets the retries too.

Four tests use the real in-memory client behind a stand-in that fails the first call(s): a whole
erasure survives one failure of every call type and ends complete; a server that stays down
fails after exactly 3 tries with growing waits; a 400 is not retried; a 503 is. With `TRIES = 1`
the retry tests fail (mutation-checked).

Not covered yet: compaction's own calls (`update_collection`, `get_collection`) and the snapshot
listing (F9) aren't retried. A failure there happens after the erasure, so it belongs with F9:
make it a gap, like F4's timeout.

No choice for you here: retrying a call that's safe to repeat has no downside except a few
seconds' wait before a real outage is reported.

### T7–T17 — The rest of the threat model

All test-first in `tests/test_findings.py` (`test_T<n>_*`). With these, every T row in
FINDINGS is fixed, decided (T3: v0.2) or accepted (R1–R4).

- **T7, weak content key.** `report.content_key` refuses a key shorter than 32 bytes, as well as
  non-hex. `erase` turns either into a one-line error before anything is erased (before this, a
  non-hex key was a raw traceback), and `doctor` shows the message.
- **T8, prompt injection into the answers probe.** No code change. A test plants an
  instruction, uses an LLM that obeys it, and checks that Verify still fails a store that holds
  the person: the identifier probe reads the records, not the LLM's answer. With that probe
  removed, the test fails (mutation-checked). README Limits says so.
- **T9, unpinned model.** The default model loads at revision
  `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, the one in the local cache that every benchmark
  ran on (checked: it loads offline). Another model loads at the `revision` given. Moving to a
  newer revision means re-running the benchmarks first. README: `HF_HUB_OFFLINE=1` in
  production.
- **T10, look-alike letters.** `profile.FOLD` folds the clear-cut Cyrillic and Greek look-alikes
  (а е о р с у х …, Α Β Ε Η …) to Latin. It's the same fold the profile and the text get, so
  Find, Verify and the re-upload gate all match "frеd@" with a Cyrillic е, and redaction spans
  still map back to the original characters (one character for one). Real Cyrillic text still
  matches itself, because both sides are folded the same way. Anything else (other scripts,
  images of text) stays residual risk R3.
- **T11, personal data in logs.** `find --show-matches` (also with `--json`) is refused when
  stdout isn't a terminal, unless `--force`. Also, outside a terminal, the person's identifiers
  in unscanned file names are printed as `[...]` ("[...] contract.pdf"). At a terminal they're
  shown in full, because the operator needs them to check the file by hand.
- **T13, lock held by another user.** The lock file is created 0600, so on Linux/macOS another
  user can't open it, and can't take the lock. The test is POSIX-only and runs in CI. A lock
  file another user created *first* in a shared folder isn't covered: keep the data folder
  private.
- **T14, very large source files.** Over 20 MB (`files.MAX_FILE_BYTES`), a file is listed as not
  scanned ("split it, or check it by hand") and the run is incomplete, like a PDF.
- **T17, locals in tracebacks.** `pretty_exceptions_show_locals=False` is now set explicitly
  in the code, so an upgrade can't turn it on. Two tests: the behaviour, and that it's explicit.

**Decided (2026-12-09, the user):** content key minimum **32 bytes** (not 16); file cap **20 MB**;
the person's identifiers in unscanned file names **hidden only outside a terminal** (a pipe or a
log), shown in full at a terminal. B5 (021's input limits, customer ID ≥ 3 characters, phone ≥ 6
digits): **kept**, no override flag; such a person is erased through their other identifiers.

### F5, F7, F9, F10, F13, F14, F16 — The rest of the failure modes

All test-first in `tests/test_findings.py` (`test_F<n>_*`). With these, every F row in
FINDINGS is fixed, or measured and not reproduced (F14).

- **F9, after the erasure.** A snapshot listing that fails (a 403, a lost connection) becomes a
  `snapshots_unknown` gap ("check by hand"), and any compaction error becomes
  `physical: compaction failed: …`, as F4 did for the timeout. Neither changes completeness:
  your F4 decision applies. Compaction's own Qdrant calls are now retried (F8).
- **F5, settings left lowered.** If the config read before compacting already holds
  compaction's own values (0.0001 / 100), an earlier run was killed mid-compaction. Restoring
  "the collection's own" settings would make them permanent, so Qdrant's defaults (0.2 / 1000)
  go back instead (`qdrant.restore_values`). `doctor` warns about the lowered settings and prints
  the PATCH to fix them now. Tested as pure functions on Qdrant's own config objects: the
  in-memory client ignores optimizer changes. Limit: if the collection had its own custom
  values, they're lost after a kill; the doctor message says "or your own values".
- **F7, LLM failure mid-Verify.** A generator error (RuntimeError, or a timeout, which urllib
  raises as TimeoutError) makes the retrieval probe `error`, a new status that counts as a fail.
  The run is incomplete, and the report is still written. Later rounds ask the LLM again, so a
  dead Ollama costs one timeout per question per round, bounded by the round limit.
- **F10, cut-off last line.** A last line with no newline that isn't JSON is skipped with a
  warning, so `index` keeps working. The next `add` truncates it before appending, which is safe
  because its `add` never returned, so that run deleted nothing (F3), and its re-run adds the
  person again. Appends are fsynced. A bad line anywhere else is damage and still raises. Read as
  bytes, so the truncate is exact with Windows `\r\n` endings (checked).
- **F13.** The query-log rewrite removes its `.tmp` in a `finally`: a full disk leaves the old
  log and nothing else.
- **F14, memory: not reproduced.** Measured with tracemalloc on the synthetic set: 2,000
  documents, Find peaks at 0.7 MB and Verify at 1.2 MB. Both already stream Qdrant pages and
  keep only hits. The "1.2 GB" in the finding was a misreading (MB, or the embedding model
  itself). No code change.
- **F16, exit codes.** If `erase_person` raises (or Ctrl-C) after the journal says a record
  changed, `erase` prints "Partly erased: … re-run the same command with --ticket …" and exits
  **2**. Before any change, the error goes through as before: exit **1**. With
  `ERASURE_PROOF_DEBUG=1` the traceback is printed too.
- **F11** (key lost): E15 and E19 were the code part; the README now says to back up both keys.

No choice for you here: each one turns a crash into either a clean stop or a listed gap.

### B2–B8 — Found while building the 021 fixes

All test-first (`test_B<n>_*`). B5 was your decision (keep 021's limits).

- **B2, the share guard.** `cli._too_much` now holds every store to its own size: the documents,
  the semantic cache, the query log and each source folder. Same floor (more than 10 records)
  and same `--max-share`. A store without a count is counted by reading it, but only when the
  plan touches more than 10 of its records. Test: a shared inbox address in 25 of 30 logged
  questions is refused ("25 of 30 records in querylog:…"), and nothing is erased.
- **B3, Windows-1252.** Source files are tried as UTF-8, then cp1252, then latin-1. cp1252 is
  what "not UTF-8" usually means for documents, and its ’ € „ (0x80–0x9F) were read as control
  characters under latin-1, so E4's apostrophe folding missed them. The five bytes cp1252 leaves
  undefined still fall through to latin-1. The file is written back in the encoding it was read
  in, so bytes round-trip (tested). F1's test now uses "Ω" as the character the file can't hold.
- **B4, bugs keep their traceback.** A new `errors.ErasureProofError(RuntimeError)` is raised
  for every message meant for the user (all 11 former `raise RuntimeError` sites). `friendly()`
  shortens only those (plus Qdrant-down and missing-file). Any other exception, a plain
  `RuntimeError` included, is a bug and shows its traceback. It subclasses RuntimeError, so every
  existing handler still works. A guard test fails if a bare `raise RuntimeError(` comes back.
- **B6.** San Marino (378) and Vatican City (379) keep the zero after the country code, like
  Italy.
- **B7.** The `ü` in `test_attack.py` is now written as escapes. A guard test fails on any literal
  combining or invisible character in a test file.
- **B8, file mode.** Before the redacted file is swapped in, `shutil.copymode` copies the
  original's mode, so a 0640 document stays 0640. Owner and group stay the process's (changing
  them needs root). The test is POSIX-only and runs in CI.

No choice for you here.

### E3–E26 — The remaining edge cases

All test-first in `tests/test_findings.py` (`test_E<n>_*`). The choices worth checking:

1. **Inputs.** A phone without an area code (`2215279`) is accepted with a warning that it
   can't match anything written with one (E3, the user's option C; `Profile.warnings`, printed
   by the CLI). If nothing matches, E1's "nothing found" flow takes over. At most **100** identifiers of one kind per request (E11).
   A blank `--ticket "   "` counts as none (E9). `--max-share` must be in (0, 1], and `nan` is
   refused (E10).
2. **One fold for matching, on both sides** (E4–E6): NFKC (fullwidth `ｆｒｅｄ＠` → `fred@`),
   every apostrophe variant → `'`, every dash variant → `-`, invisible characters dropped.
   The profile's input and the text get the same fold. **Not** done: homoglyphs (a Cyrillic
   `е`). That needs a confusables table and stays with T10 / residual risk R3.
3. **International email domains** match in both forms, `müller.de` ↔ `xn--mller-kva.de`
   (E7).
4. **Customer IDs** allow one separator between characters (`P01` = `P-01` = `P 01`), never
   inside a longer ID (`P-012`, `P010`) (E8). The suppression gate stores a second token without
   the separators beside the old one, so it follows the same rule and old entries still match.
5. **Escapes are decoded for matching, everywhere** (E12–E14): JSON `ü`, HTML `&uuml;` /
   `&#64;`, and quoted-printable `=C3=BC` or a soft line break. Each maps back to the whole
   escape, so a redaction removes it. **The cost:** quoted-printable runs are decoded in every
   text, not only `.eml`. Upper-case hex only, so ordinary `x=40` is rare. **A stray decode can
   also hide an identifier:** in `IBAN=DE67…`, `=DE` reads as a code and the IBAN is gone. So
   ambiguous codes are searched both decoded and as written, and a match in either counts. HTML
   codes have one meaning and are always decoded: `a&#46;fred@…` is `a.fred@…`, someone else.
   Alternative: decode per file type only, which would miss QP text that ended up in the vector
   store or query log.
6. **Base64 email bodies are listed, not decoded** (E14): the headers are scanned, the file is
   `not_scanned`, and the run is incomplete. Redacting inside base64 means re-encoding the
   part, which is a bigger change than this finding warranted.
7. **The suppression key is never silently remade** (E15): adding refuses when entries exist
   but the key is gone, and `erase --apply` checks this before deleting anything. The first
   key file is created exclusively (`O_EXCL`, mode 0600), so a concurrent first erasure uses
   it instead of overwriting it (E19, and most of T5).
8. **`index` and `erase --apply` never overlap** (E21): both hold `<suppression>.lock` for the
   whole command. A second one waits up to 30 s, then stops with "another `index` or `erase`
   is running". The RAG app's own indexing doesn't take this lock; that's a documented limit.
9. **A busy query log stops the run before the first delete** (E18), not halfway.
10. **Late cache entries** (E23): after the last round, any cache entry built from a chunk the
    run deleted or redacted is invalidated and counted as deleted.
11. **The report header names the content key** (E26): `content_key_id`, an HMAC of a fixed
    label under the key. It's stable per key, reveals nothing, and tells which key made a
    report's `id-hmac` values after a rotation.

**Not built, on purpose:** E20 (concurrent appends to the suppression list) has no
deterministic failing test yet; E24 is built with F17.

### Your decisions, built (2026-12-08)

All test-first in `tests/test_findings.py`; 267 tests pass.

1. **E1 wording:** "Search completed: nothing found." in the dry run, the question and the
   final status (`cli.NOTHING_FOUND`).
2. **E3, option C:** a phone without an area code is kept. `Profile.warnings` explains it can't
   match a number written with one, and every command prints it as a warning.
3. **T2 operator:** the report header gains `operator`: `--operator` (or
   `ERASURE_PROOF_OPERATOR`), otherwise `getuser()@hostname`. Without a login name (some
   containers) it's `unknown@host`, so the run isn't stopped for it. Follow-ups record their
   own operator. It's scrubbed like every ID, in case someone erases themselves.
4. **F3 order:** the suppression entry is added after the last pre-flight check and the
   confirmation, and **before the first delete**. `SuppressionList.add` is now idempotent (the
   same tokens under the same key aren't added twice), because re-running a run that died
   halfway is now the normal recovery.
5. **E27 request date:** `--received YYYY-MM-DD` goes in the header as `request_received`, and
   the close entry gets `days_used` (UTC calendar days). A wrong format or a future date stops
   the run before anything is touched. **Not built:** a gap or warning past the one-month
   deadline. Art. 12(3) allows two more months with notice to the person, so "late" depends on
   whether an extension was given, which the tool doesn't know.
6. **E16 lift:** `erasure-proof lift-suppression --email … --ticket …`. Choices to check:
   - **What gets lifted:** every entry sharing at least one *strong* identifier (email, phone,
     IBAN, customer ID) with what's given. A name alone is refused: it could lift a
     namesake's block. A person whose entry has email and phone loses the whole block when
     lifted by email; that's the point (they're back as a customer).
   - **Accountability:** a ticket is required (asked for at a terminal, refused in a script),
     a terminal confirms unless `--yes`, and it writes its own closed, hash-chained report
     (`suppression_lifted` entries with only date and key version; close status `lifted`).
   - **Safety:** the same lock as `index`/`erase`, the report folder checked first, and the
     list rewritten atomically (tmp + fsync + replace). Nothing matching exits 1 with no
     report. If the report write fails after the lift, the lines are printed and it exits 2,
     like `erase` (the fallback is now one helper, `_write_or_print`).
7. **T3:** stated in README Limits; anchoring stays in v0.2.

---

## 023 — Compliance review fixes (docs/COMPLIANCE.md)

**Status:** Decided by the user (2026-12-10): took Claude's recommendation on C1, C2 and C3.
Built test-first in `tests/test_compliance.py` (13 tests); 356 tests pass.

The `compliance-review` skill read the tool against GDPR's text (not legal advice). It found
one claim that could be false: the CLI said "send the confirmation, the report is closed"
**for every run**, including incomplete ones and ones with records still waiting for a human.

| Item | Decision | Built |
|---|---|---|
| **C1** what the confirmation may say | A fourth status, `complete_pending_review`: Verify passed but name-only records or near-copy questions wait for a human. Its confirmation **states the count** and promises a follow-up. `incomplete` and `nothing_found` get **no confirmation file**, and the CLI says "Don't send a confirmation". | `report.status`, `report.pending`, `report.awaiting_review`, `cli.erase` |
| **C2** restored snapshots | Build `rescreen` now: the upload gate (018) run over a whole collection, dry run first, `--apply` deletes/redacts and compacts. Same lock as `index` and `erase` (E21). | `rescreen.py`, `cli.rescreen` |
| **C3** records a law says to keep | Warn now (README: point `--sources` at RAG copies, never the system of record). Exempting records inside the tool (Art. 18 restriction) in v0.2. | README only |
| C4 "no personal data" | Reworded: no identifiers, but pseudonymous personal data to the company (ticket link, operator). | README |
| C5 telling the person | The report header records `suppressed`; the confirmation then explains the coded token and how to have it removed. | `report.start`, `report.confirmation` |
| C6–C9, C11 | README: retention guidance, the Art. 12(3) extension, `followup --event recipient_notified=…` (tested, no code change), operator is personal data, card numbers and health data out of scope. | README |

**Why C1 matters most:** the confirmation goes to the person. Telling them their data is gone
while, on the benchmark, about 6 records per request still wait for a reviewer would be the
one statement in the tool that isn't true. The alternatives were: `complete` requires zero
pending reviews (honest, but every real run would end "incomplete", and the status would stop
meaning anything); or keep `complete` and only change the wording (the status in the report
would still overclaim).

**Found while re-recording the demo:** the CLI's summary line still said a bare `COMPLETE`
for a `complete_pending_review` run. It now says `COMPLETE, PENDING REVIEW … N for a human`
(`test_C1_cli_summary_line_matches_the_report_status`).

**C2 behaviour to know:** `rescreen` follows the gate's rules exactly, so a record with no
owner tag that holds an erased person's email is *redacted*, not deleted, as for an upload.

**Changed by this:** `docs/example-report.jsonl` was made before C1/C5 (its status says
`complete` while it lists 11 records for review). Regenerate it with
`benchmark example-report`.

---

## 024 — Second failure-mode review: G1–G17, fixed test-first

**Status:** Decided by the user (2026-12-28): took Claude's proposals as built.
Tests: `tests/test_failure_modes.py` (56), named after the finding each one proves fixed.

| # | Choice | Built | Alternative, and why not |
|---|---|---|---|
| 024.1 | G1: how a re-run finds what a dead run left | Erase the vector store **last** | Keep the document IDs in the journal: those IDs can name the person |
| 024.2 | G9: an identifier in another payload field | **Redact** it there, by the same rules as text (a name alone goes to review) | Only list it as a gap: the data stays |
| 024.3 | G3: who may finish an `incomplete` run | Only a request with **all** of that run's strong identifiers; more may be added. The journal holds them as keyed tokens until the run is closed | Any run of the ticket: a typo would find nothing and be reported as `complete` |
| 024.4 | G11: replacing an index | In place: upload, delete stale points, compact | A second collection and an alias: Qdrant can't give an alias the name of an existing collection, so the first switch would need a delete anyway |

**024.3 adds hashes of identifiers to a file**, which 005 refuses for *reports*. The difference:
the journal is deleted when a run closes it, never leaves the company, and its tokens are keyed
with the suppression key under a different label than the list's. Without any key (`--no-suppress`
and no content key) nothing is stored, and an `incomplete` run can't be finished as complete.

**What 024.4 costs:** `index` used to drop the old collection's files at once. Now old text is
only marked deleted until compaction, so `index` compacts, and says so if that fails.

**Still not covered:** identifiers inside document IDs, payload field *names* and decimal numbers.
A batch is 256 chunks whatever their size, so chunks over about 120 KB each could still
exceed Qdrant's limit.

**Checked:** the Find benchmark is unchanged on all 2,000 documents.

---

## 025 — Second threat model: T18–T28, and compaction that is checked (G18)

**Status:** Decided by the user (2026-12-28): took Claude's proposals as built.
Tests: `tests/test_threats.py` (48) and G18/T18 in `tests/test_failure_modes.py`.

| # | Choice | Built | Alternative, and why not |
|---|---|---|---|
| 025.1 | T20: a record that shares the person's `doc_id` | Tagged with another owner: kept (its text is still searched). Untagged under a shared ID, or two files with one ID: **review** | Delete them all, as before: one wrong or planted ID destroys someone else's records |
| 025.2 | T19: who can put a person on the suppression list | Plain entries **stop the run**. Hashed ones aren't signed: made without the key, their tokens match nobody | Sign every entry: old lists would need migrating, for no extra protection against deletion |
| 025.3 | T21: identifiers as options | Still allowed, but `--person` or the prompt is recommended | Remove the options: breaks every script |
| 025.4 | T27: personal data in a follow-up | Refused by shape (email, phone, IBAN). Names can't be recognised that way | Free text with a warning: the report can't be edited afterwards |
| 025.5 | G18: small segments | Merge them; rewrite the whole collection only below 10,000 points. Then **ask Qdrant** if deleted points are left | Report small segments as a gap: the text of a small cache would stay on disk after every run |

**025.1 means more work for a reviewer** when IDs are reused. Changes 008.

**025.2 changes T12**, where an old plain entry was still honoured. The error says how to replace it.

**G18 corrects 017**, which was measured on 2,000 points only and so never met a small segment.
On a cluster, or with a key that can't read telemetry, the result can't be checked and the report
says so.

**Not covered:** someone who can write to the suppression list can still *remove* entries.
Qdrant's Windows build can't delete old segment files at all ("Failed to remove segment" in its
log), so the bytes on disk were not re-measured for G18; that needs Docker or Linux.

---

## 026 — A similar email is a question, and how an IBAN or phone may be written

**Status:** Decided by the user (2026-12-28; separators and number words 2026-12-29).
Tests: `tests/test_lookalikes.py`.

**The problem.** `_george@example.net` can be George's address in Markdown italics, or belong to
another person. Nothing in the text says which. Erasing it could destroy someone else's data;
ignoring it silently could leave George's behind in a run that says `complete`.

| # | Choice | Built | Alternative, and why not |
|---|---|---|---|
| 026.1 | An email with `_` before the person's address | In a terminal, `erase --apply` shows both addresses and **asks yes or no before anything is erased**. Enter means no | Strip the `_` and erase: could erase another person |
| 026.2 | The same, in a script | Not asked (020). The email stays, and the run ends `complete_pending_review` | Fail the run: one odd address would block every scheduled erasure |
| 026.3 | George's phone, IBAN or customer ID in the **same record** | Settles it: the email is his, no question | His usual email settles it too: two addresses side by side are often two people |
| 026.4 | IBAN and phone separators: one rule for both | **Any** sign counts as the same separator (space, dot, comma, dash, slash, `_`, `:`, `\|` …), up to five in a row, plus one line break. In the text, at the upload check and as typed. Every digit still has to fit, and a `+` starts another number | A list of allowed signs, as before: each check found one more that was missing, and the run said `complete` |
| 026.5 | The same shapes in a follow-up note (025.4) | Refused with any of these separators | Spaces only, as before: `DE67-3562…` got into a closed report |
| 026.6 | Numbers in words | German and English words count as digits in a phone or IBAN: `null eins fünf eins`, `einundfünfzig`, `zero one fifty-one`. In the text, at the upload check, as typed and in follow-up notes | In names, emails and customer IDs too: `a ten percent discount` would become customer `A10` |
| 026.7 | More than five signs in a row | Not matched: a real system doesn't write a number that way | No limit: digits far apart in a text would be joined into one number |

An answer of no counts for that address in every record of the run. The report records each
answer, never the address. `_` **after** the address (`…@example.net_backup`) needs no question:
a domain can't contain `_`, so the address ends there.

**Not covered:** more than five signs in a row (`0151      221`) and words the list in
`number_words.py` doesn't hold ("null hunderteinundfünfzig"), and customer IDs in words
("P null eins") are still missed (`tests/test_known_gaps.py`).

---

## Open questions

- [x] Does Qdrant's delete physically remove data, and when? Measured 2026-11-27: not until
  the segment is vacuumed; the WAL keeps it until rotation; snapshots keep it. See 017.
- [x] spaCy or Presidio for German names? Tested 2026-11-26 on 367 planted mentions: same
  recall (97%), spaCy faster. See 012.
- [x] Stopping re-ingested documents from bringing the person back: built 2026-11-27 as a
  gate against a hashed suppression list. A doc-hash list misses every edited re-upload. See 018.
- [x] The semantic cache: invalidate entries by the source chunks they came from, not only by
  text match. Built 2026-11-26, see 013.
- [x] Answered 2026-11-28, see 019: the same document. What does "nearby" (009) mean once long documents are chunked, especially semantically?
  A semantic chunker splits a document by topic, so the header chunk ("Customer: Fred
  Hernandez <fred@…>") and the complaint chunk ("He was charged twice…") get separated. The
  name-only chunk then drops to review, and a pronoun-only chunk has no identifier to match at
  all. Options: spread a strong hit to sibling chunks of the same `doc_id`; delete every chunk
  of a document the person owns; rely on Verify's similarity and RAG probes for chunks with no
  identifier. Add a pronoun-only chunk to the benchmark on purpose and measure whether it leaks.
  Depends on 004. (Phase 3)
- [x] The RAG demo only retrieves chunks so far. Add answer generation with a local model,
  for example through Ollama, so the RAG probe can check answers. Done 2026-11-24, see 007.
- [x] A German question ("Was wissen wir über Fred Hernandez?") got "Ich weiß es nicht" while
  the English one answered. Is that retrieval or the 4B model? **It's the model** (checked
  2026-11-24 against the Qdrant server): both questions retrieve the same 5 chunks in the same
  order, and llama3.1 and mistral answer the German question fully. Feeds into 007.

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
