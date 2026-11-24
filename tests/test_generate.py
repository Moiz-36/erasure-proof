import io
import json
import urllib.error

import pytest

from erasure_proof import generate
from erasure_proof.generate import OllamaGenerator, build_prompt
from erasure_proof.records import Chunk


def _chunk(doc_id: str, text: str) -> Chunk:
    return Chunk(chunk_id=f"{doc_id}#0", doc_id=doc_id, owner_id=None, text=text)


def test_prompt_numbers_passages_in_retrieval_order():
    prompt = build_prompt("Who?", [_chunk("d1", "first"), _chunk("d2", "second")])
    assert prompt.index("[1] (d1)\nfirst") < prompt.index("[2] (d2)\nsecond")
    assert prompt.endswith("Question: Who?")


def test_ollama_request_is_deterministic_and_returns_answer(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent["url"] = request.full_url
        sent["body"] = json.loads(request.data)
        return io.BytesIO(json.dumps({"response": "  An answer.\n"}).encode())

    monkeypatch.setattr(generate.urllib.request, "urlopen", fake_urlopen)
    out = OllamaGenerator(model="m", url="http://ollama:11434/").answer("Q?", [_chunk("d1", "t")])

    assert out == "An answer."
    assert sent["url"] == "http://ollama:11434/api/generate"
    assert sent["body"]["model"] == "m"
    assert sent["body"]["stream"] is False
    assert sent["body"]["options"] == {"temperature": 0, "seed": 0}


def test_unreachable_ollama_gives_actionable_error(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(generate.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="ollama pull m"):
        OllamaGenerator(model="m").answer("Q?", [])
