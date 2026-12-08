"""`erasure-proof doctor`: is this machine ready to find and erase someone?

Each check returns a Check with a status and, when something is wrong, the command that fixes
it. Only the things an erasure can't run without are "fail" (Qdrant, the documents collection, a
broken key or suppression list); the optional parts (Ollama, spaCy, the content key) are "warn",
because the tool works without them and says what it skips.

Read-only: doctor never creates a collection, a key file or a log.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Status = Literal["ok", "warn", "fail"]

QDRANT_FIX = "start it: docker run -p 6333:6333 qdrant/qdrant  (or set QDRANT_URL)"


@dataclass
class Check:
    name: str
    status: Status
    detail: str
    fix: str = ""


def run_checks(
    qdrant_url: str,
    collection: str,
    cache_collection: str,
    query_log: Path,
    suppression: Path,
    model: str,
    ollama_url: str,
) -> list[Check]:
    checks = _qdrant(qdrant_url, collection, cache_collection)
    checks.append(_query_log(query_log))
    checks.append(_ollama(model, ollama_url))
    checks.append(_content_key())
    checks.append(_suppression(suppression))
    checks.append(_spacy())
    return checks


def failed(checks: list[Check]) -> bool:
    return any(c.status == "fail" for c in checks)


def _qdrant(url: str, collection: str, cache_collection: str) -> list[Check]:
    from erasure_proof.stores.qdrant import QdrantStore

    store = QdrantStore.connect(url, collection)
    try:
        store.client.get_collections()
    except Exception as e:  # noqa: BLE001 - any failure here means "not reachable"
        reason = getattr(e, "__cause__", None) or e
        return [
            Check("Qdrant", "fail", f"not reachable at {url} ({reason})", QDRANT_FIX),
            Check(f"collection {collection!r}", "fail", "not checked: Qdrant is down"),
        ]
    out = [Check("Qdrant", "ok", f"reachable at {url}")]

    if not store.client.collection_exists(collection):
        out.append(
            Check(f"collection {collection!r}", "fail", "missing", "run: erasure-proof index")
        )
    else:
        n = store.count()
        out.append(
            Check(f"collection {collection!r}", "ok", f"{n} chunks")
            if n
            else Check(f"collection {collection!r}", "warn", "empty", "run: erasure-proof index")
        )

    if store.client.collection_exists(cache_collection):
        cache = QdrantStore(store.client, cache_collection)
        out.append(Check(f"cache {cache_collection!r}", "ok", f"{cache.count()} entries"))
    else:
        out.append(Check(f"cache {cache_collection!r}", "ok", "none yet (`ask` creates it)"))
    return out


def _query_log(path: Path) -> Check:
    if not path.exists():
        return Check("query log", "ok", f"none yet at {path} (`ask` creates it)")
    with path.open(encoding="utf-8") as f:
        n = sum(1 for line in f if line.strip())
    return Check("query log", "ok", f"{n} questions in {path}")


def _ollama(model: str, url: str) -> Check:
    from erasure_proof.generate import OllamaGenerator

    try:
        OllamaGenerator(model=model, url=url).check()
    except RuntimeError as e:
        fix = f"ollama serve, then: ollama pull {model}"
        return Check("Ollama", "warn", f"{e} Only `ask` and `erase --answers` need it.", fix)
    return Check("Ollama", "ok", f"{model} at {url}")


def _content_key() -> Check:
    from erasure_proof.report import CONTENT_KEY_ENV, content_key

    fix = (
        f"set {CONTENT_KEY_ENV} to 64 hex characters, e.g. from: "
        'python -c "import secrets; print(secrets.token_hex(32))"'
    )
    try:
        key = content_key()
    except ValueError:
        return Check("content key", "fail", f"{CONTENT_KEY_ENV} is not valid hex", fix)
    if key is None:
        return Check(
            "content key",
            "warn",
            f"{CONTENT_KEY_ENV} not set: reports will have no content hashes (a listed gap)",
            fix,
        )
    return Check("content key", "ok", f"{CONTENT_KEY_ENV} set ({len(key) * 8}-bit)")


def _suppression(path: Path) -> Check:
    from erasure_proof.suppress import KEYS_ENV, SuppressionList

    s = SuppressionList(path)
    try:
        n = len(s.gates())  # builds every gate: catches a missing key version or a bad line
    except (RuntimeError, ValueError, TypeError) as e:
        return Check(
            "suppression list",
            "fail",
            f"{path}: {e}",
            f"restore the key file {s.key_path.name} or set {KEYS_ENV}",
        )
    if n == 0:
        return Check("suppression list", "ok", f"empty ({path})")
    source = KEYS_ENV if os.environ.get(KEYS_ENV) else s.key_path.name
    versions = ", ".join(sorted(s.keys(), key=int)) or "-"
    return Check(
        "suppression list", "ok", f"{n} erased people; keys from {source} (versions {versions})"
    )


def _spacy() -> Check:
    from erasure_proof.verify.names import MODELS

    fix = "uv sync --group ner"
    if importlib.util.find_spec("spacy") is None:
        return Check("spaCy", "warn", "not installed: only `erase --names` needs it", fix)
    missing = [m for m in MODELS.values() if importlib.util.find_spec(m) is None]
    if missing:
        return Check("spaCy", "warn", f"models missing: {', '.join(missing)}", fix)
    return Check("spaCy", "ok", f"installed, models {', '.join(MODELS.values())}")
