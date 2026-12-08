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

**Status:** Proposed (2026-12-08). Built in `cli.erase_cmd` (`_interactive()`), tested in
`tests/test_cli_friendly.py`. Waiting for the user's decision.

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
