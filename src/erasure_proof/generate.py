"""Answer generation for the RAG demo, using a local model served by Ollama.

Retrieval alone only shows which chunks come back. Verify's RAG probe (Phase 3) has to check what
the pipeline would actually *say* about a person, so the demo needs a generator. The model runs
locally for the same reason the embedder does: an erasure tool shouldn't send personal data to a
third party. See DECISIONS.md 007.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Protocol

from erasure_proof.errors import ErasureProofError
from erasure_proof.net import is_local
from erasure_proof.records import Chunk

DEFAULT_MODEL = "llama3.1:8b"  # DECISIONS.md 007
DEFAULT_OLLAMA_URL = "http://localhost:11434"

SYSTEM_PROMPT = (
    "You answer questions about a company's internal documents. "
    "Use only the numbered context passages. If they don't contain the answer, say you don't know. "
    "Answer in the language of the question."
)


class Generator(Protocol):
    def answer(self, question: str, context: Sequence[Chunk]) -> str: ...


def build_prompt(question: str, context: Sequence[Chunk]) -> str:
    """Number the passages so the model (and a reader of the probe log) can tell them apart."""
    passages = "\n\n".join(f"[{i}] ({c.doc_id})\n{c.text}" for i, c in enumerate(context, 1))
    return f"Context:\n{passages}\n\nQuestion: {question}"


class OllamaGenerator:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _open(self, request, timeout: float):
        if is_local(self.url):  # T25: prompts hold people's documents; no proxy to localhost
            direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return direct.open(request, timeout=timeout)
        return urllib.request.urlopen(request, timeout=timeout)

    def check(self) -> None:
        """Raise RuntimeError unless Ollama is reachable and has the model. Cheap: no generation.

        Called before anything destructive, so a missing Ollama can't fail a run halfway.
        """
        try:
            with self._open(f"{self.url}/api/tags", timeout=10) as response:
                names = {m["name"] for m in json.loads(response.read()).get("models", [])}
        except urllib.error.URLError as e:
            raise ErasureProofError(f"Could not reach Ollama at {self.url} ({e.reason}).") from e
        if self.model not in names and f"{self.model}:latest" not in names:
            raise ErasureProofError(
                f"Ollama has no model {self.model!r}; run `ollama pull {self.model}`."
            )

    def answer(self, question: str, context: Sequence[Chunk]) -> str:
        body = {
            "model": self.model,
            "system": SYSTEM_PROMPT,
            "prompt": build_prompt(question, context),
            "stream": False,
            # Temperature 0 and a fixed seed: the same question over the same chunks should give
            # the same answer, so a probe that passes once passes again.
            "options": {"temperature": 0, "seed": 0},
        }
        request = urllib.request.Request(
            f"{self.url}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._open(request, timeout=self.timeout) as response:
                return json.loads(response.read())["response"].strip()
        except urllib.error.URLError as e:
            raise ErasureProofError(
                f"Could not reach Ollama at {self.url} ({e.reason}). "
                f"Is it running, and has `ollama pull {self.model}` been done?"
            ) from e
