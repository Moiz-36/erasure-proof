"""What people read, compared word for word with tests/e2e/output/*.txt.

After an intended change: E2E_UPDATE=1 uv run pytest tests/e2e/test_output.py, and review the
difference like any other code change.
"""

import os
import re
from pathlib import Path

import pytest

from tests.e2e.world import FRED, World

EXPECTED = Path(__file__).with_name("output")
NAMES = ["help", "erase-help", "doctor", "dry-run", "complete", "confirmation", "pending-review",
         "pending-confirmation", "incomplete", "nothing-found"]  # fmt: skip


def _plain(text: str, world: World) -> str:
    """Without what differs from run to run: paths, ports, IDs, hashes, times and spacing."""
    for path in (str(world.folder), world.folder.as_posix()):
        text = text.replace(path, "<folder>")
    text = text.replace("\\", "/").replace(world.server.url, "<qdrant>")
    text = re.sub(r"\b[0-9a-f]{64}\b", "<hash>", text)
    text = re.sub(r"\b[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", "<id>", text)
    text = re.sub(r"\b[cq]-[0-9a-f]{12}\b", "<entry>", text)
    text = re.sub(r"\d{4}-\d\d-\d\d(T[\d:.]+(\+00:00|Z)?)?", "<date>", text)
    text = re.sub(r"\d+\.\ds\b", "<time>", text)
    text = re.sub(r"\(\d+ warnings", "(<n> warnings", text)
    text = re.sub(r"[ \t]{3,}|[─━]{2,}|-{4,}", "  ", text)
    text = text.translate(str.maketrans("╭╮╰╯", "┌┐└┘"))  # rich draws other corners on Windows
    lines = [line.rstrip() for line in text.splitlines()]
    # Left out: optional parts that depend on the computer, and look-alikes with equal scores,
    # which come in any order.
    skip = re.compile(r"Ollama|spaCy|Python|\(score 1\.00\)")
    return "\n".join(x for x in lines if not skip.search(x)).strip() + "\n"


@pytest.fixture(scope="module")
def output(server, tmp_path_factory):
    w = World(server, tmp_path_factory.mktemp("output"))
    out = {"help": w.ok("--help").stdout, "erase-help": w.ok("erase", "--help").stdout}

    def confirmation() -> str:
        (path,) = w.reports.glob("*.confirmation.txt")
        text = path.read_text(encoding="utf-8")
        path.unlink()
        return text

    w.fill()
    out["doctor"] = w.run("doctor").stdout
    out["dry-run"] = w.ok("erase", *FRED, "--sources", str(w.sources)).stdout
    out["complete"] = w.erase().stdout
    out["confirmation"] = confirmation()
    anna = ["--first-name", "Anna", "--last-name", "Schmidt", "--customer-id", "C-55"]
    named = w.sources / "named.txt"
    named.write_text("Anna Schmidt called about parcels.", encoding="utf-8")
    out["pending-review"] = w.erase(who=anna, ticket="T-2").stdout
    out["pending-confirmation"] = confirmation()
    (w.sources / "scan.pdf").write_bytes(b"%PDF-1.7 a scan")
    out["incomplete"] = w.erase(who=["--customer-id", "C-56"], ticket="T-3").stdout
    r = w.erase(who=["--customer-id", "C-999"], ticket="T-4")
    out["nothing-found"] = r.stdout + r.stderr
    yield {name: _plain(text, w) for name, text in out.items()}
    w.close()


@pytest.mark.parametrize("name", NAMES)
def test_output_reads_as_agreed(output, name):
    path = EXPECTED / f"{name}.txt"
    if os.environ.get("E2E_UPDATE"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(output[name], encoding="utf-8", newline="\n")
    assert output[name] == path.read_text(encoding="utf-8")
