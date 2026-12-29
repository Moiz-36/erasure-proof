"""`erasure-proof doctor`: is this machine ready to find and erase someone?

Each check returns a Check with a status and, when something is wrong, the command that fixes
it. Only the things an erasure can't run without are "fail" (Qdrant, the documents collection, a
broken key or suppression list); the optional parts (Ollama, spaCy, the content key) are "warn",
because the tool works without them and says what it skips.

Read-only: doctor never creates a collection, a key file or a log.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Literal

from erasure_proof.errors import ErasureProofError
from erasure_proof.net import is_local

Status = Literal["ok", "warn", "fail"]

QDRANT_FIX = "start it: docker run -p 127.0.0.1:6333:6333 qdrant/qdrant  (or set QDRANT_URL)"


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
    checks.insert(1, qdrant_security(qdrant_url))
    checks.append(_query_log(query_log))
    checks.append(_ollama(model, ollama_url))
    checks.append(ollama_security(ollama_url))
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
        config = store.client.get_collection(collection).config.optimizer_config
        out.append(compaction_settings(collection, config))
        try:  # G14: a sample is enough to spot a collection another tool wrote
            for _ in islice(store.iter_chunks(), 256):
                pass
        except ErasureProofError as e:
            fix = "point --collection at one made by `erasure-proof index`"
            out.append(Check(f"format of {collection!r}", "fail", str(e), fix))

    if store.client.collection_exists(cache_collection):
        cache = QdrantStore(store.client, cache_collection)
        out.append(Check(f"cache {cache_collection!r}", "ok", f"{cache.count()} entries"))
    else:
        out.append(Check(f"cache {cache_collection!r}", "ok", "none yet (`ask` creates it)"))
    return out


def _network_address() -> str | None:
    """This computer's address on its network, or None when it isn't on one."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # UDP: picks the interface, sends nothing
        except OSError:
            return None
        return s.getsockname()[0]


def _reachable(address: str | None, port: int) -> bool:
    if address is None:
        return False
    try:
        with socket.create_connection((address, port), timeout=1):
            return True
    except OSError:
        return False


def qdrant_security(url: str) -> Check:
    """Is the Qdrant connection protected (FINDINGS T1)? A warning, not a failure.

    On this machine an open Qdrant is normal. Anywhere else, without an API key, anyone who can
    reach it can read every document or put an erased person back; and a key sent over plain
    http can be read off the network. Warn rather than fail: a Qdrant on a private Docker
    network (http://qdrant:6333) can be acceptable, and doctor can't see the network.
    """
    from urllib.parse import urlsplit

    from erasure_proof.stores.qdrant import API_KEY_ENV

    if url in (":memory:", ""):
        return Check("Qdrant security", "ok", "in memory")
    parts = urlsplit(url)
    if is_local(url):
        # T18: `docker run -p 6333:6333` listens on every network interface, not just this one.
        if not os.environ.get(API_KEY_ENV) and _reachable(_network_address(), parts.port or 6333):
            return Check(
                "Qdrant security",
                "warn",
                "local, but other computers on your network can reach it too and it has no API "
                "key: anyone there can read every document or re-insert an erased person",
                "publish it to this computer only: docker run -p 127.0.0.1:6333:6333 "
                f"(in docker-compose.yml too), or enable an API key and set {API_KEY_ENV}",
            )
        return Check("Qdrant security", "ok", f"local ({parts.hostname})")
    if not os.environ.get(API_KEY_ENV):
        return Check(
            "Qdrant security",
            "warn",
            f"{parts.hostname} is not local and {API_KEY_ENV} is not set: anyone who can reach "
            "it can read every document or re-insert an erased person",
            f"enable an API key in Qdrant and set {API_KEY_ENV}",
        )
    if parts.scheme != "https":
        return Check(
            "Qdrant security",
            "warn",
            f"the API key goes to {parts.hostname} over plain http and can be read off the network",
            "use an https:// URL (TLS in Qdrant or a proxy in front)",
        )
    return Check("Qdrant security", "ok", f"API key over https to {parts.hostname}")


def compaction_settings(collection: str, optimizer_config) -> Check:
    """Did an erasure die mid-compaction and leave the vacuum thresholds lowered (F5)?

    Then the collection vacuums on almost every write, which slows the RAG app down. The next
    erasure puts Qdrant's defaults back; this says so, with the command to do it now.
    """
    from erasure_proof.stores.qdrant import PAYLOADS_WERE_ON_DISK, QDRANT_DEFAULTS, left_lowered

    name = f"compaction settings {collection!r}"
    if not left_lowered(optimizer_config):
        return Check(name, "ok", f"deleted_threshold {optimizer_config.deleted_threshold}")
    threshold, minimum = QDRANT_DEFAULTS
    was_on_disk = PAYLOADS_WERE_ON_DISK.get(optimizer_config.deleted_threshold)
    params = (
        ""
        if was_on_disk is None
        else f', "params": {{"on_disk_payload": {json.dumps(was_on_disk)}}}'
    )
    return Check(
        name,
        "warn",
        "still lowered by an erasure that was stopped mid-compaction: every write vacuums",
        f"PATCH /collections/{collection} with "
        f'{{"optimizers_config": {{"deleted_threshold": {threshold}, '
        f'"vacuum_min_vector_number": {minimum}}}{params}}} (or your own values); the next erasure '
        "also restores these defaults",
    )


def _query_log(path: Path) -> Check:
    if not path.exists():
        return Check("query log", "ok", f"none yet at {path} (`ask` creates it)")
    with path.open(encoding="utf-8", errors="replace") as f:  # G6: a damaged line still counts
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


def ollama_security(url: str) -> Check:
    """Are the documents in a prompt encrypted on their way to the model (T25)?"""
    if is_local(url) or url.startswith("https://"):
        return Check("Ollama security", "ok", "local" if is_local(url) else "https")
    return Check(
        "Ollama security",
        "warn",
        "not local and not https: `ask` and `erase --answers` send whole documents to it, "
        "readable to anyone on the way",
        "use an https:// URL (a proxy with TLS in front of Ollama), or run Ollama here",
    )


def _content_key() -> Check:
    from erasure_proof.report import CONTENT_KEY_ENV, content_key

    fix = (
        f"set {CONTENT_KEY_ENV} to 64 hex characters, e.g. from: "
        'python -c "import secrets; print(secrets.token_hex(32))"'
    )
    try:
        key = content_key()
    except ValueError as e:  # not hex, or too short (T7)
        return Check("content key", "fail", str(e), fix)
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
