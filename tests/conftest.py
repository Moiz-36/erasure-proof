import hashlib
import math
from dataclasses import asdict

import pytest
import typer.rich_utils

from benchmark.dataset import Dataset, Generator
from erasure_proof.ingest import index, to_chunks
from erasure_proof.stores.qdrant import QdrantStore


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder, so tests never download a model."""

    dim = 64

    def embed(self, texts):
        out = []
        for text in texts:
            v = [0.0] * self.dim
            for token in text.lower().split():
                v[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


@pytest.fixture(autouse=True)
def _plain_usage_errors(monkeypatch):
    """Typer forces coloured output when GITHUB_ACTIONS is set, and the colour codes split
    option names ("--max-share") in usage errors, so CI fails where a laptop passes.
    Tests check what a script sees: plain text."""
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return Generator(seed=7).generate(n_people=5, n_docs=50)


@pytest.fixture
def store(dataset, embedder):
    s = QdrantStore.connect(":memory:", collection="test")
    index(s, embedder, to_chunks([asdict(d) for d in dataset.documents]))
    return s
