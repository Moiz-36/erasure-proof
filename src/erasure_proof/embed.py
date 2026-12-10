"""Local embedding model. See DECISIONS.md 002 for why this model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# FINDINGS T9: the Hugging Face commit every benchmark in this repo was measured with. Unpinned,
# a changed upstream model would silently change the similarity probe and every threshold
# tuned on it (014.2's 0.8 near-copy cut-off). Moving to a newer revision means re-running the
# benchmarks first.
DEFAULT_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, revision: str | None = None) -> None:
        self.model_name = model_name
        # The default model is pinned; another model is loaded at the revision given, if any.
        self.revision = revision or (DEFAULT_REVISION if model_name == DEFAULT_MODEL else None)
        self._model = None

    @property
    def model(self):
        # Imported lazily: loading torch takes seconds, and tests use a fake embedder instead.
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, revision=self.revision)
        return self._model

    @property
    def dim(self) -> int:
        return self.model.get_embedding_dimension()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts), normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return vectors.tolist()
