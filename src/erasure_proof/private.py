"""Files that hold personal data are readable by their owner only (T24). No effect on Windows."""

import os
import shutil
from pathlib import Path


def opener(path, flags: int) -> int:
    """For `open(..., opener=opener)`: a file it creates gets mode 0600. An existing one keeps
    its own."""
    return os.open(path, flags, 0o600)


def swap_in(tmp: Path, path: Path) -> None:
    """Replace `path` by `tmp`, keeping the mode of the file that is replaced. Without this a
    0600 log would come back with whatever mode the new file happened to get."""
    shutil.copymode(path, tmp)
    os.replace(tmp, path)
