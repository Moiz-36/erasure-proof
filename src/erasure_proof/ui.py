"""Terminal output for the CLI: one rich Console, status colours, symbols that degrade safely.

Kept apart from cli.py so the commands read as logic, not formatting.

Two rules shape this file:
  - Output is often piped or captured (CI, tests, the demo script). There, rich writes no colour
    codes and nothing wraps at 80 columns, so a line like "delete the whole document?" stays on
    one line and can be grepped.
  - Windows consoles that aren't UTF-8 can't print ✓ / ✗. The symbols fall back to ASCII.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager

from rich.console import Console
from rich.table import Table

STYLE = {
    "ok": "green",
    "pass": "green",
    "warn": "yellow",
    "fail": "bold red",
    "error": "bold red",
    "info": "cyan",
}
_FANCY = {"ok": "✓", "pass": "✓", "warn": "!", "fail": "✗", "error": "✗", "info": "·"}
_ASCII = {"ok": "+", "pass": "+", "warn": "!", "fail": "x", "error": "x", "info": "-"}


def console(err: bool = False) -> Console:
    """A fresh Console on the current stdout/stderr (tests swap them, so don't cache it).

    Not a terminal: no colour, no wrapping (soft_wrap), and tables as wide as $COLUMNS says,
    else wide enough that they don't fold (rich's default for a pipe is 80).
    """
    stream = sys.stderr if err else sys.stdout
    terminal = stream.isatty()
    columns = os.environ.get("COLUMNS", "")
    return Console(
        file=stream,
        soft_wrap=True,
        highlight=False,
        width=None if terminal else int(columns) if columns.isdigit() else 200,
        no_color=not terminal,
    )


def symbol(status: str, c: Console) -> str:
    fancy = (c.encoding or "").lower().replace("-", "").startswith("utf")
    return (_FANCY if fancy else _ASCII).get(status, "?")


def badge(status: str, c: Console, width: int = 4) -> str:
    """'PASS' / 'FAIL' / 'WARN' in its colour, padded so columns line up."""
    word = status.upper()
    style = STYLE.get(status)
    return f"[{style}]{word:<{width}}[/]" if style else f"{word:<{width}}"  # unknown: plain


def table(*columns: str, title: str | None = None) -> Table:
    t = Table(*columns, title=title, title_justify="left", box=None, pad_edge=False)
    t.header_style = "bold"
    return t


@contextmanager
def working(c: Console, message: str):
    """A spinner while a slow step runs (model load, erasure). Silent when piped."""
    if c.is_terminal:
        with c.status(message):
            yield
    else:
        yield
