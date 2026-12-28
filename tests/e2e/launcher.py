"""Run the real CLI in this process, without the two models, and optionally die on the way.

E2E_KILL="before:files" ends the process, as `kill -9` would, just before the first change to
that store; "after:files" just after it. Stores: cache, log, files, documents. Also
"before:compact" and "before:report".

E2E_PAUSE="files" waits there instead, until a file named "resume" appears in the current folder;
"answer" waits while the language model is writing. A file named "paused" says it got there. So a
test can put two processes in an exact order instead of hoping for one.

E2E_MODELS keeps the real models. It lives here so that the product has no test hook.
"""

import os
import time
from pathlib import Path

from erasure_proof import cli, report
from erasure_proof.stores.files import SourceFileStore
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.stores.query_log import QueryLogStore
from erasure_proof.stores.semantic_cache import SemanticCache
from tests.conftest import FakeEmbedder

KILLED = 9
ANSWER = "It was approved on Tuesday."  # holds no identifier: only derived_from ties it to anyone


def _die() -> None:
    os._exit(KILLED)


def _pause() -> None:
    Path("paused").touch()
    for _ in range(600):
        if Path("resume").exists():
            return
        time.sleep(0.1)
    raise TimeoutError("nobody resumed this process")


def _stop_around(owner, name: str, when: str, stop, applies=lambda self, args: True) -> None:
    real = getattr(owner, name)

    def wrapped(self, *args, **kwargs):
        if not applies(self, args):
            return real(self, *args, **kwargs)
        if when == "before":
            stop()
        out = real(self, *args, **kwargs)
        if when == "after":
            stop()
        return out

    setattr(owner, name, wrapped)


def _arm(when: str, where: str, stop) -> None:
    if where == "compact":
        _stop_around(QdrantStore, "compact", when, stop)
        return
    if where == "report":
        _stop_around(report.Report, "write", when, stop)
        return
    owner = {
        "cache": SemanticCache,
        "log": QueryLogStore,
        "files": SourceFileStore,
        "documents": QdrantStore,
    }[where]

    def applies(self, args) -> bool:
        # An empty list changes nothing, and the cache is a Qdrant collection too.
        return bool(args[0]) and (owner is not QdrantStore or self.collection == "documents")

    for name in ("delete_chunks", "replace_chunks"):
        _stop_around(owner, name, when, stop, applies)


class _Model:
    def __init__(self, **_): ...

    def answer(self, question, context):
        if os.environ.get("E2E_PAUSE") == "answer":
            _pause()
        return ANSWER


if __name__ == "__main__":
    if not os.environ.get("E2E_MODELS"):
        cli.SentenceTransformerEmbedder = FakeEmbedder
        cli.OllamaGenerator = _Model
    if kill := os.environ.get("E2E_KILL"):
        _arm(*kill.split(":"), _die)
    if (pause := os.environ.get("E2E_PAUSE")) and pause != "answer":
        _arm("before", pause, _pause)
    cli.main()
