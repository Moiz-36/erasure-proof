# Erasure Proof

Erase one person from a RAG system, check that nothing about them can still be retrieved,
and write a deletion report that can't be quietly edited.

> **Status: Phase 3 (Erase + Verify) in progress.** Find, Erase and Verify run end to end and
> are measured against the ground truth. The tamper-evident report comes in Phase 4. See
> [DECISIONS.md](DECISIONS.md) for every design choice.

## Results so far (2,000 synthetic documents, 50 erasure requests)

| Strategy | Appearances still stored | Namesakes' docs deleted | Meeting notes etc. deleted |
|---|---|---|---|
| Naive (delete by owner ID) | 57% | 0/5 | 0/150 |
| Keyword (also exact name or email) | 30% | **5/5** | 46/150 |
| Erasure Proof, on its own | 29% | 0/5 | 0/150 |
| Erasure Proof + human review (~2 records per request) | **3%** | 0/5 | 0/150 |

The review row assumes a perfect reviewer, so it is a best case. Name-only mentions are never
erased automatically, because the name might belong to someone else (DECISIONS.md 009, 014).

## Quick start (Phase 1)

```bash
uv sync

# 1. Generate the synthetic fake-company dataset (no real personal data)
uv run python -m benchmark generate

# 2. Measure how much of each planted person survives naive and keyword deletes
uv run python -m benchmark baseline

# 3. Measure Find recall and precision against the ground truth
uv run python -m benchmark find

# 4. The same for the side copies: source files, query log, semantic cache
uv run python -m benchmark side

# Optional: run against a real Qdrant server instead of in-memory mode
docker compose up -d
uv run python -m benchmark baseline --qdrant-url http://localhost:6333

# Small RAG demo over the dataset (needs the Qdrant server above, and Ollama for answers:
# `ollama pull llama3.1:8b`)
uv run erasure-proof index
uv run erasure-proof ask "What do we know about <a name from data/dataset/people.json>?"
uv run erasure-proof ask "..." --no-answer   # retrieval only, no Ollama needed
# `ask` logs every question to data/runtime/query_log.jsonl and caches answers in Qdrant,
# like a real deployment would. Those copies are what `find` has to cover too.

# Erase one person: dry run first, then --apply (delete, redact + re-embed, then Verify)
uv run erasure-proof erase --first-name Fred --last-name Hernandez \
    --email fred.hernandez@example.net --customer-id P01
uv run erasure-proof erase ... --apply

# Find every trace of one person (read-only). Matched text is hidden unless --show-matches.
uv run erasure-proof find --first-name Fred --last-name Hernandez \
    --email fred.hernandez@example.net --customer-id P01 --sources path/to/source/files
```

## Tests

```bash
uv run pytest
```
