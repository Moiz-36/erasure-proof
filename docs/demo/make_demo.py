"""Record the README demo GIF from real command output.

    DEMO_QDRANT=path/to/qdrant uv run --group demo python docs/demo/make_demo.py

Runs index -> ask -> erase --apply -> ask -> verify-report for an invented company, in a
throwaway folder and on a throwaway Qdrant server that this script starts and stops, so no real
index is touched. The GIF shows what the commands really printed: only the waiting time is cut
and long paths and hashes are shortened. The two questions are answered through a pipe, so the
tool is told it has a person at a terminal, and the typed "n" and "y" are drawn in afterwards.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "demo.gif"

DOCUMENTS = [
    ("ticket-1042", "P01", "Fred Hernandez, fred.hernandez@example.net: my parcel arrived broken."),
    ("call-note", None, "Broken parcel: call zero one five one, two two one, five two seven nine."),
    ("refund-list", None, "Broken parcel, refund 40 EUR to DE67/3562/0000/0012/3456/78."),
    ("ticket-1077", "C20", "_fred.hernandez@example.net: which parcel sizes do you offer?"),
    ("ticket-1080", "C21", "Anna Schmidt: my parcel arrived two days late."),
    ("faq", None, "A parcel that arrived broken is refunded within 14 days."),
    ("hours", None, "The warehouse is open from 8 to 17, Monday to Friday."),
    ("returns", None, "Print the return label and drop the box at any shop."),
    ("newsletter", None, "Our winter sale starts on the first Monday in January."),
]
QUESTION = "Whose parcel arrived broken?"
# (option, value) pairs per line, so the command wraps where a person would wrap it.
PERSON = [
    ["--email", "fred.hernandez@example.net", "--customer-id", "P01"],
    ["--phone", "0151 2215279", "--iban", "DE67 3562 0000 0012 3456 78"],
]
# A public demo key, like the example report's. Never a real one.
DEMO_CONTENT_KEY = "de" * 32

COLS, ROWS = 92, 30
FONT_SIZE = 15
PAD = 14


# ---------------------------------------------------------------------------- recording

# The CLI as a person at a terminal gets it, although its input is a pipe here.
AT_A_TERMINAL = "from erasure_proof import cli; cli._interactive = lambda: True; cli.main()"


@contextmanager
def qdrant(home: Path) -> Iterator[str]:
    """A server of our own on free ports; its address."""
    if not os.environ.get("DEMO_QDRANT"):
        sys.exit("Set DEMO_QDRANT to a Qdrant binary (github.com/qdrant/qdrant/releases).")
    ports = []
    for _ in range(2):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            ports.append(str(s.getsockname()[1]))
    env = os.environ | {
        "QDRANT__SERVICE__HOST": "127.0.0.1",
        "QDRANT__SERVICE__HTTP_PORT": ports[0],
        "QDRANT__SERVICE__GRPC_PORT": ports[1],
        "QDRANT__STORAGE__STORAGE_PATH": str(home / "storage"),
        "QDRANT__STORAGE__SNAPSHOTS_PATH": str(home / "snapshots"),
        "QDRANT__TELEMETRY_DISABLED": "true",
    }
    url = f"http://127.0.0.1:{ports[0]}"
    server = subprocess.Popen(
        [os.environ["DEMO_QDRANT"]],
        cwd=home,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(url, timeout=5).close()
                break
            except OSError:
                time.sleep(0.2)
        else:
            sys.exit("Qdrant didn't start.")
        yield url
    finally:
        server.kill()
        server.wait()


def run(args: list[str], cwd: Path, url: str, answers: str = "") -> str:
    """Run one erasure-proof command and return what it printed (stdout only)."""
    env = os.environ | {
        "QDRANT_URL": url,
        "COLUMNS": str(COLS - 1),
        "PYTHONIOENCODING": "utf-8",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TRANSFORMERS_VERBOSITY": "error",
        "ERASURE_PROOF_CONTENT_KEY": DEMO_CONTENT_KEY,
    }
    done = subprocess.run(
        [sys.executable, "-c", AT_A_TERMINAL, *args],
        check=False,
        cwd=cwd,
        env=env,
        input=answers,
        capture_output=True,
        encoding="utf-8",
    )
    if done.returncode != 0:
        sys.exit(f"{args!r} failed:\n{done.stdout}\n{done.stderr}")
    # Model-loading progress bars go to stderr; keep only the tool's own lines.
    return done.stdout


def record() -> list[str]:
    """What the four commands of the demo printed, in order."""
    person = [word for line in PERSON for word in line]
    ask = ["ask", QUESTION, "--no-answer", "--k", "4"]
    with tempfile.TemporaryDirectory(prefix="erasure-demo-", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        (work / "documents.jsonl").write_text(
            "".join(
                json.dumps({"doc_id": i, "owner_id": o, "text": t}) + "\n" for i, o, t in DOCUMENTS
            ),
            encoding="utf-8",
        )
        with qdrant(work) as url:
            run(["index", "documents.jsonl"], work, url)
            before = run(ask, work, url)
            erased = run(
                ["erase", *person, "--apply", "--ticket", "DSR-42"], work, url, answers="n\ny\n"
            )
            after = run(ask, work, url)
            (report,) = (work / "data/runtime/reports").glob("*.jsonl")
            root = re.search(r"Root hash: (\w+)", erased).group(1)
            checked = run(["verify-report", str(report), "--root", root], work, url)
    return [before, erased, after, checked]


# ---------------------------------------------------------------------------- rendering

BG = (24, 26, 33)
FG = (214, 218, 226)
DIM = (128, 134, 150)
GREEN = (110, 200, 140)
YELLOW = (230, 190, 90)
BLUE = (130, 170, 255)
RED = (240, 120, 120)
WHITE = (245, 245, 245)

# First match wins; the rest of a line is FG.
STYLES = [
    (r"^# .*", BLUE),
    (r"^\$ .*|^ {4}--.*", WHITE),
    (r"\[y/N\]: [yn]$", WHITE),
    (r"\[(PHONE|IBAN|EMAIL)\]", GREEN),
    (r"\bPASS\b|^COMPLETE.*|^OK:.*", GREEN),
    (r"^Please check:|_fred\.hernandez@example\.net", YELLOW),
    (r"Fred Hernandez|(?<!_)fred\.hernandez@example\.net(?!:$)", RED),
    (r"zero one five one, two two one, five two seven nine|DE67/3562/\S+\d", RED),
    (r"^\[\d\].*|^action .*|^== .*|^  The write-ahead.*|^  \(wal.*", DIM),
    (r"^Deletion report:|^Root hash:", BLUE),
]
STYLE = re.compile("|".join(f"(?P<s{i}>{p})" for i, (p, _) in enumerate(STYLES)))


def load_font() -> ImageFont.FreeTypeFont:
    for name in ("CascadiaMono.ttf", "consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc"):
        try:
            return ImageFont.truetype(name, FONT_SIZE)
        except OSError:
            continue
    sys.exit("No monospace font found (tried Cascadia Mono, Consolas, DejaVu Sans Mono, Menlo).")


def wrap(text: str) -> list[str]:
    lines = []
    for raw in text.strip("\n").splitlines():
        indent = " " * (len(raw) - len(raw.lstrip()))
        lines += textwrap.wrap(raw, COLS - 1, subsequent_indent=indent) or [""]
    return lines


class Screen:
    """A fixed-size terminal that scrolls, and remembers a frame after every change."""

    def __init__(self) -> None:
        self.font = load_font()
        _, top, _, bottom = self.font.getbbox("M")
        self.cw = self.font.getlength("M")
        self.ch = int((bottom - top) * 1.6)
        self.size = (int(PAD * 2 + self.cw * COLS), PAD * 2 + self.ch * ROWS)
        self.lines: list[str] = []
        self.frames: list[Image.Image] = []
        self.durations: list[int] = []

    def frame(self, ms: int, cursor: bool = False) -> None:
        img = Image.new("RGB", self.size, BG)
        draw = ImageDraw.Draw(img)

        def put(row: int, col: int, text: str, color: tuple[int, int, int]) -> None:
            draw.text((PAD + col * self.cw, PAD + row * self.ch), text, font=self.font, fill=color)

        shown = self.lines[-ROWS:]
        for row, line in enumerate(shown):
            pos = 0
            for m in STYLE.finditer(line):
                put(row, pos, line[pos : m.start()], FG)
                put(row, m.start(), m.group(), STYLES[int(m.lastgroup[1:])][1])
                pos = m.end()
            put(row, pos, line[pos:], FG)
        if cursor:
            x, y = PAD + self.cw * len(shown[-1]), PAD + (len(shown) - 1) * self.ch
            draw.rectangle([x, y + 2, x + self.cw - 1, y + self.ch - 4], fill=FG)
        self.frames.append(img)
        self.durations.append(ms)

    def type(self, line: str, step: int = 3) -> None:
        self.lines.append("")
        for end in range(step, len(line) + step, step):
            self.lines[-1] = line[:end]
            self.frame(30, cursor=True)

    def scene(self, title: str, command: list[str], output: str, pause: int) -> None:
        """One step on a cleared screen."""
        self.lines = [f"# {title}", ""]
        self.frame(1500)
        for line in command:
            self.type(line)
        self.frame(500, cursor=True)
        self.lines.append("")
        for line in wrap(output):
            self.lines.append(line)
            if m := re.search(r"(?<=\[y/N\]: )[yn]$", line):
                self.lines[-1] = line[: m.start()]
                self.frame(3500, cursor=True)  # time to read the question
                self.lines[-1] = line
                self.frame(900)
            else:
                self.frame(60)
        self.frame(pause)


def tidy(output: str) -> str:
    """Shorter hashes, IDs and paths, and the answers a person typed."""
    output = output.replace("\\", "/")
    output = re.sub(r"\b([0-9a-f]{12})[0-9a-f]{52}\b", r"\1…", output)
    output = re.sub(r"\b([0-9a-f]{8})(-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", r"\1…", output)
    output = output.replace("data/runtime/", "")
    for answer in "ny":  # a terminal shows what was typed, and its line break; a pipe doesn't
        output = re.sub(r"\[y/N\]: (?!n\n)", rf"[y/N]: {answer}\n\n", output, count=1)
    return output


def render(outputs: list[str]) -> None:
    before, erased, after, checked = map(tidy, outputs)
    ask = [f'$ erasure-proof ask "{QUESTION}" --no-answer --k 4']
    erase = ["$ erasure-proof erase --apply --ticket DSR-42 \\"]
    for i, line in enumerate(PERSON):
        words = " ".join(f'"{w}"' if " " in w else w for w in line)
        erase.append(f"    {words}" + " \\" * (i < len(PERSON) - 1))
    report, root = re.search(r"(reports/\S+)\nRoot hash: (\S+)", erased).groups()
    screen = Screen()
    screen.scene("1/4  Fred wants to be forgotten. The RAG still finds him:", ask, before, 5500)
    screen.scene(
        "2/4  Erase him. A look-alike address is a question, not a guess:", erase, erased, 6000
    )
    screen.scene("3/4  Ask again. Fred is gone, the other customers are not:", ask, after, 5500)
    verify = [f"$ erasure-proof verify-report {report} --root {root}"]
    screen.scene("4/4  The report proves it, without naming him:", verify, checked, 5000)
    # One shared palette keeps the GIF small and the colours stable between frames.
    # It is taken from the last frame of every scene and question, so no colour is missing.
    key = [f for f, ms in zip(screen.frames, screen.durations, strict=True) if ms >= 3000]
    strip = Image.new("RGB", (screen.size[0], screen.size[1] * len(key)))
    for i, f in enumerate(key):
        strip.paste(f, (0, i * screen.size[1]))
    palette = strip.quantize(colors=128)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in screen.frames]
    frames[0].save(
        OUT,
        save_all=True,
        append_images=frames[1:],
        duration=screen.durations,
        loop=0,
        optimize=True,
    )
    seconds, size = sum(screen.durations) / 1000, OUT.stat().st_size / 1e6
    print(f"Wrote {OUT.relative_to(REPO)}: {len(frames)} frames, {seconds:.0f} s, {size:.1f} MB")


if __name__ == "__main__":
    render(record())
