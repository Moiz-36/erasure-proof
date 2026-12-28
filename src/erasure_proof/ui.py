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
import re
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


# Control characters (except tab and newline) and the marks that reverse text direction.
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_BREAK = re.compile("[\t\n\u2028\u2029]")


def _shown(m: re.Match[str]) -> str:
    return m.group().encode("unicode_escape").decode("ascii")


class _Console(Console):
    """T26: text from an uploaded document or a file name is shown, never obeyed. An escape code
    in it could clear a line and draw a green "COMPLETE". Every string rich prints, table cells
    included, comes through here; rich adds its own colours afterwards."""

    def render_str(self, text: str, **kwargs):
        return super().render_str(_CONTROL.sub(_shown, text.replace("\r\n", "\n")), **kwargs)


def one_line(text: str) -> str:
    """An ID or file name for the middle of a line: a line break in it can't fake a new line."""
    return _BREAK.sub(_shown, text)


def tolerant(stream):
    """The stream, set to print what it can't encode as an escape instead of raising (G13): a
    file name that isn't valid UTF-8 must not stop a run that has already erased something."""
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="backslashreplace")
    return stream


def console(err: bool = False) -> Console:
    """A fresh Console on the current stdout/stderr (tests swap them, so don't cache it).

    Not a terminal: no colour, no wrapping (soft_wrap), and tables as wide as $COLUMNS says,
    else wide enough that they don't fold (rich's default for a pipe is 80).
    """
    stream = tolerant(sys.stderr if err else sys.stdout)
    terminal = stream.isatty()
    columns = os.environ.get("COLUMNS", "")
    return _Console(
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
