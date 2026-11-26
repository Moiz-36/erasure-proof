# Erasure Proof

Erase one person from a RAG system, check that nothing about them can still be retrieved,
and write a deletion report that can't be quietly edited.

> **Status: Phase 2 (Find) complete.** The baselines run, and Find (person profile, metadata,
> content and fuzzy matching, plus provenance for cached answers) is measured against the ground
> truth across four stores: the vector database, source files, the query log and the semantic
> cache. Erase, Verify and the report come next. See [DECISIONS.md](DECISIONS.md) for every design choice so far.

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
# `ollama pull gemma3:4b`)
uv run erasure-proof index
uv run erasure-proof ask "What do we know about <a name from data/dataset/people.json>?"
uv run erasure-proof ask "..." --no-answer   # retrieval only, no Ollama needed
# `ask` logs every question to data/runtime/query_log.jsonl and caches answers in Qdrant,
# like a real deployment would. Those copies are what `find` has to cover too.

# Find every trace of one person (read-only). Matched text is hidden unless --show-matches.
uv run erasure-proof find --first-name Fred --last-name Hernandez \
    --email fred.hernandez@example.net --customer-id P01 --sources path/to/source/files
```

## Tests

```bash
uv run pytest
```
