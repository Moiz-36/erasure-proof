"""J10: the real embedding model and a real language model. Slow, so nightly.

E2E_MODELS is the name of a model that Ollama on this computer has.
"""

import os

import pytest

from tests.e2e.world import EMAIL, MARKER

MODEL = os.environ.get("E2E_MODELS")
pytestmark = pytest.mark.skipif(not MODEL, reason="set E2E_MODELS to an Ollama model")
QUESTION = f"What does the note {MARKER} ask for?"


def test_J10_a_person_is_erased_with_the_real_embedding_model(world):
    world.ok("index", str(world.dataset))
    world.ok("ask", f"who is {EMAIL}", "--no-answer")
    assert "own" in world.ok("ask", MARKER, "--no-answer", "--no-log").stdout  # control
    r = world.erase()
    assert r.returncode == 0, r.stdout + r.stderr
    found = world.ok("ask", MARKER, "--no-answer", "--no-log").stdout
    assert f"{MARKER} please" not in found
    assert world.left_of_fred() == []


@pytest.mark.skipif(MODEL == "embedding", reason="needs Ollama")
def test_J10_a_real_answer_is_cached_and_then_erased(world):
    world.ok("index", str(world.dataset))
    world.ok("ask", QUESTION, "--no-log", "--model", MODEL)
    assert len(world.points("semantic_cache")) == 1  # control
    r = world.erase()
    assert r.returncode == 0, r.stdout + r.stderr
    assert world.points("semantic_cache") == {}


@pytest.mark.skipif(MODEL == "embedding", reason="needs Ollama")
def test_J10_the_answers_probe_passes_after_an_erasure(world):
    world.ok("index", str(world.dataset))
    r = world.erase("--answers", "--model", MODEL)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(world.reports.glob("*.confirmation.txt"))
