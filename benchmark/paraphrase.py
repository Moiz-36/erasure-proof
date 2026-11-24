"""LLM paraphrasing of benchmark documents through a local Ollama model, with a cache.

The model only sees masked text: identifiers are already ⟦n⟧ tokens (see dataset.mask), so it
can make the prose realistic but can't change who is mentioned or how. DECISIONS.md 010.

Every answer is cached in a JSONL file keyed by (model, prompt version, seed, masked text). The
cache is committed with the dataset, so `generate --paraphrase` rebuilds the exact same
documents without Ollama, and an interrupted run continues where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path

PROMPT_VERSION = 1
SYSTEM_PROMPT = (
    "You rewrite internal company documents so they read like a real employee wrote them. "
    "Keep the language, the document type, the header lines and every fact. Vary the wording "
    "and sentence structure. Tokens like ⟦0⟧ stand for names and contact details: copy every "
    "token exactly, never translate, explain or add new ones. Output only the rewritten document."
)
LANG_HINT = {"en": "The document is in English.", "de": "Das Dokument ist auf Deutsch."}


class OllamaParaphraser:
    def __init__(
        self,
        model: str = "gemma3:4b",
        cache_path: Path = Path("data/dataset/paraphrase_cache.jsonl"),
        url: str = "http://localhost:11434",
        seed: int = 0,
        retries: int = 1,
        timeout: float = 300.0,
    ) -> None:
        self.model, self.url, self.seed = model, url.rstrip("/"), seed
        self.retries, self.timeout = retries, timeout
        self.cache_path = cache_path
        self.cache: dict[str, str | None] = {}
        if cache_path.exists():
            with cache_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.cache[row["key"]] = row["output"]

    def _key(self, masked: str, attempt: int) -> str:
        raw = f"{self.model}|{PROMPT_VERSION}|{self.seed + attempt}|{masked}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def paraphrase(self, masked_text: str, lang: str) -> str | None:
        """Return the model's rewrite. Validation (are all tokens kept?) is the caller's job;
        here we only retry when the output obviously lost tokens."""
        tokens = set(_tokens(masked_text))
        out = None
        for attempt in range(self.retries + 1):
            key = self._key(masked_text, attempt)
            if key not in self.cache:
                self._store(key, self._call(masked_text, lang, self.seed + attempt))
            out = self.cache[key]
            if out is not None and set(_tokens(out)) == tokens:
                return out
        return out

    def _call(self, masked: str, lang: str, seed: int) -> str:
        body = {
            "model": self.model,
            "system": f"{SYSTEM_PROMPT} {LANG_HINT[lang]}",
            "prompt": masked,
            "stream": False,
            # Some variety is the point, but a fixed seed keeps it reproducible.
            "options": {"temperature": 0.7, "seed": seed},
        }
        request = urllib.request.Request(
            f"{self.url}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read())["response"].strip()

    def _store(self, key: str, output: str | None) -> None:
        self.cache[key] = output
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "output": output}, ensure_ascii=False) + "\n")


def _tokens(text: str) -> list[str]:
    return re.findall(r"⟦\d+⟧", text)
