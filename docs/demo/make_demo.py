"""Record the README demo GIF from real command output.

    uv run --group demo python docs/demo/make_demo.py

Runs find -> erase (dry run) -> erase --apply -> verify-report against the Qdrant server,
in a throwaway folder (its own sources copy, query log, suppression list and reports), and
renders what the commands actually printed into docs/demo.gif. Nothing is typed by hand:
only the waiting time is cut, and long paths are shortened.

Needs: the Docker Qdrant server, with the synthetic dataset indexed (`erasure-proof index`).
The erasure changes that index, so the script re-indexes at the end (about 90 s).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "demo.gif"

PERSON = (
    "--first-name Fred --last-name Hernandez --email fred.hernandez@example.net "
    "--customer-id P01 --gender m"
)
STORES = "--sources sources --query-log query_log.jsonl --suppression suppression.jsonl --report-dir reports"
# A public demo key, like the example report's. Never a real one.
DEMO_CONTENT_KEY = "de" * 32

COLS, ROWS = 92, 34
FONT_SIZE = 15
PAD = 14
COLORS = {
    "bg": (24, 26, 33),
    "fg": (214, 218, 226),
    "dim": (128, 134, 150),
    "prompt": (110, 200, 140),
    "cmd": (240, 240, 240),
    "pass": (110, 200, 140),
    "warn": (230, 190, 90),
    "head": (130, 170, 255),
    "comment": (150, 150, 170),
}


# ---------------------------------------------------------------------------- recording


def run(args: str, cwd: Path, env: dict[str, str]) -> str:
    """Run one erasure-proof command and return what it printed (stdout only)."""
    cmd = ["uv", "run", "--project", str(REPO), "erasure-proof", *args.split()]
    done = subprocess.run(
        cmd, check=False, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8"
    )
    if done.returncode != 0:
        sys.exit(f"{args!r} failed:\n{done.stdout}\n{done.stderr}")
    # Model-loading progress bars go to stderr; keep only the tool's own lines.
    return done.stdout


def record() -> list[tuple[str, str]]:
    """Return (command shown, output) pairs, in order."""
    work = Path(tempfile.mkdtemp(prefix="erasure-demo-"))
    shutil.copytree(REPO / "data" / "runtime" / "example" / "sources", work / "sources")
    env = {
        **os.environ,
        "COLUMNS": str(COLS),
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TRANSFORMERS_VERBOSITY": "error",
        "ERASURE_PROOF_CONTENT_KEY": DEMO_CONTENT_KEY,
    }
    steps = []
    try:
        steps.append(("# Fred Hernandez asks to be forgotten. First: where is he?", ""))
        out = run(f"find {PERSON} --sources sources --query-log query_log.jsonl", work, env)
        steps.append((f"erasure-proof find {PERSON} --sources sources", out))

        steps.append(("# Dry run: the plan, nothing changed", ""))
        out = run(f"erase {PERSON} {STORES}", work, env)
        steps.append((f"erasure-proof erase {PERSON} --sources sources", out))

        steps.append(("# Erase, verify, compact, write the report", ""))
        out = run(f"erase {PERSON} {STORES} --apply --ticket DSR-2026-0042", work, env)
        steps.append(("erasure-proof erase ... --apply --ticket DSR-2026-0042", out))

        report = next((work / "reports").glob("*.jsonl"))
        root = re.search(r"Root hash: (\w+)", out).group(1)
        steps.append(("# Anyone holding the root can check the report is the original", ""))
        out = run(f"verify-report {report} --root {root}", work, env)
        steps.append(
            (
                f"erasure-proof verify-report reports/{report.name[:8]}….jsonl --root {root[:12]}…",
                out,
            )
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)

    work_str = str(work)

    def tidy(o: str) -> str:
        return (
            o.replace(work_str + os.sep, "").replace(work_str, ".").replace("reports\\", "reports/")
        )

    return [(c, tidy(o)) for c, o in steps]


# ---------------------------------------------------------------------------- rendering


def load_font() -> ImageFont.FreeTypeFont:
    for name in ("CascadiaMono.ttf", "consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc"):
        try:
            return ImageFont.truetype(name, FONT_SIZE)
        except OSError:
            continue
    sys.exit("No monospace font found (tried Cascadia Mono, Consolas, DejaVu Sans Mono, Menlo).")


def wrap(text: str, width: int) -> list[str]:
    lines = []
    for raw in text.rstrip("\n").splitlines() or [""]:
        indent = len(raw) - len(raw.lstrip())
        while len(raw) > width:
            cut = raw.rfind(" ", indent + 1, width)
            cut = cut if cut > indent else width
            lines.append(raw[:cut])
            raw = " " * (indent + 4) + raw[cut:].lstrip()
        lines.append(raw)
    return lines


def color_for(line: str) -> str:
    s = line.strip()
    if s.startswith("$ #"):
        return "comment"
    if s.startswith("$"):
        return "cmd"
    if "PENDING REVIEW" in s or "await review" in s or "awaits review" in s:
        return "warn"  # C1: finished, but records wait for a human
    if "PASS" in s or s.startswith(("OK:", "COMPLETE")):
        return "pass"
    if "WARN" in s or s.startswith("warn:"):
        return "warn"
    if s.startswith(("HIGH", "REVIEW", "== Round", "Deletion report", "Root hash")):
        return "head"
    if s.startswith(("searched ", "action ", "Dry run")):  # table headers (rich output)
        return "dim"
    return "fg"


class Screen:
    """A fixed-size terminal that scrolls, and remembers a frame after every change."""

    def __init__(self, font: ImageFont.FreeTypeFont) -> None:
        self.font = font
        _, top, _, bottom = font.getbbox("M")
        self.cw = font.getlength("M")
        self.ch = int((bottom - top) * 1.55)
        self.size = (int(PAD * 2 + self.cw * COLS), PAD * 2 + self.ch * ROWS)
        self.lines: list[str] = []
        self.frames: list[Image.Image] = []
        self.durations: list[int] = []

    def frame(self, ms: int, cursor: bool = False) -> None:
        img = Image.new("RGB", self.size, COLORS["bg"])
        draw = ImageDraw.Draw(img)
        for row, line in enumerate(self.lines[-ROWS:]):
            y = PAD + row * self.ch
            if line.startswith("$ "):
                draw.text((PAD, y), "$", font=self.font, fill=COLORS["prompt"])
                draw.text(
                    (PAD + self.cw * 2, y), line[2:], font=self.font, fill=COLORS[color_for(line)]
                )
            else:
                draw.text((PAD, y), line, font=self.font, fill=COLORS[color_for(line)])
        if cursor:
            row = min(len(self.lines), ROWS) - 1
            x = PAD + self.cw * len(self.lines[-1])
            y = PAD + row * self.ch
            draw.rectangle([x, y + 2, x + self.cw - 1, y + self.ch - 4], fill=COLORS["fg"])
        self.frames.append(img)
        self.durations.append(ms)

    def type_command(self, cmd: str) -> None:
        """Type a command a few characters per frame, wrapped like a terminal would."""
        full = wrap("$ " + cmd, COLS - 1)
        self.lines.append("$ ")
        self.frame(400, cursor=True)
        step = 1 if cmd.startswith("#") else 4
        for i, target in enumerate(full):
            if i:
                self.lines.append("")
            start = 2 if i == 0 else 0
            for end in range(start + step, len(target) + step, step):
                self.lines[-1] = target[: min(end, len(target))]
                self.frame(30, cursor=True)
        self.frame(500, cursor=True)

    def print_output(self, text: str) -> None:
        for line in wrap(text, COLS - 1):
            self.lines.append(line)
            self.frame(70)
        self.frame(1800)


def render(steps: list[tuple[str, str]]) -> None:
    screen = Screen(load_font())
    for cmd, out in steps:
        if cmd.startswith("# ") and screen.lines:
            screen.lines.append("")
        screen.type_command(cmd)
        if out:
            screen.print_output(out)
    screen.frame(4000)
    # One shared palette keeps the GIF small and the colours stable between frames.
    palette = screen.frames[-1].quantize(colors=32)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in screen.frames]
    frames[0].save(
        OUT,
        save_all=True,
        append_images=frames[1:],
        duration=screen.durations,
        loop=0,
        optimize=True,
    )
    print(f"Wrote {OUT.relative_to(REPO)}: {len(frames)} frames, {OUT.stat().st_size / 1e6:.1f} MB")


def reindex() -> None:
    print("Re-indexing the dataset (the demo erased Fred)…")
    subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(REPO),
            "erasure-proof",
            "index",
            "--suppression",
            str(Path(tempfile.mkdtemp()) / "suppression.jsonl"),
        ],
        cwd=REPO,
        check=True,
        capture_output=True,
    )


if __name__ == "__main__":
    steps = record()
    render(steps)
    if "--no-reindex" not in sys.argv:
        reindex()
