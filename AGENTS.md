# Working on Erasure Proof

A false "complete" is the worst bug this project can have. When unsure, fail or send to review.

## Before you say it is done

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest -q
```

Show the evidence: the command you ran and what it printed. For a CLI change, include the
output of the command itself on the synthetic dataset (README, "Quick start").

## Feature map

| What the user calls it | Command | Code | Proof it works |
|---|---|---|---|
| Check my setup | `doctor` | `doctor.py` | `tests/test_cli_friendly.py` |
| Load documents | `index` | `ingest.py`, `suppress.py` (upload gate) | `tests/test_suppress.py` |
| Ask the RAG | `ask` | `generate.py` | `tests/test_generate.py` |
| Find a person | `find` | `profile.py`, `find/` | `tests/test_find.py`, `tests/test_properties.py` |
| Erase a person | `erase` | `pipeline.py`, `erase/`, `verify/` | `tests/test_erase.py`, `tests/test_failure_modes.py` |
| The deletion report | `verify-report`, `followup` | `report.py` | `tests/test_report.py`, `tests/test_properties.py` |
| Block re-uploads | `rescreen`, `lift-suppression`, `rotate-suppression-key` | `rescreen.py`, `suppress.py` | `tests/test_compliance.py`, `tests/test_findings.py` |
| Known misses | | `find/content.py` | `tests/test_known_gaps.py` |

## Rules a tool can't check

- Fix the cause, in the module that owns it. Don't patch each caller.
- A bug fix starts with a test that fails without the fix.
- Never change an expected value, a benchmark result or a `GAPS` entry to make a test pass.
- A comment gives a reason the code can't show. No change history, no restating the code.
- Don't create Markdown files. A design decision goes in `DECISIONS.md`, and only when asked.

Import rules are in `tests/test_architecture.py`, lint rules in `pyproject.toml`. If you get the
same correction twice, propose a check there instead of a new line here.
