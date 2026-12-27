"""Capture local source files and configuration files."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rich.text import Text

_SOURCE = {
    ".json",
    ".yaml",
    ".yml",
    ".py",
    ".pyi",
    ".ipynb",
    ".sh",
    ".toml",
    ".ini",
    ".cfg",
    ".txt",
    ".md",
    ".lock",
    ".c",
    ".cpp",
    ".h",
    ".cu",
    ".bat",
    ".ps1",
}
_SKIP = {"__pycache__", "venv", "node_modules", "dist", "build", "wandb", "swanlog"}
_SECRET = re.compile(
    r"password|passwd|secrets?|token$|api[_-]?key|private[_-]?key|credentials?", re.I
)


def _files(root: Path, exclude: Path) -> Iterator[Path]:
    def fail(error: OSError) -> None:
        raise error

    for folder, dirs, names in os.walk(root, onerror=fail):
        base = Path(folder)
        dirs[:] = sorted(
            name
            for name in dirs
            if not name.startswith(".")
            and name not in _SKIP
            and not re.fullmatch(r"snapshot(?:-\d+)?", name)
            and not (base / name).is_symlink()
            and base / name != exclude
        )
        for name in sorted(names):
            path = base / name
            if name.startswith(".") or path.suffix.lower() not in _SOURCE:
                continue
            if not _SECRET.fullmatch(path.stem) and not path.is_symlink() and path.is_file():
                yield path


def _report(content: Text) -> None:
    from rich.console import Console

    logger = logging.getLogger("grayai.snapshot")
    if logger.hasHandlers() and logger.isEnabledFor(logging.INFO):
        buffer = StringIO()
        Console(file=buffer, color_system=None, force_jupyter=False, width=120).print(content)
        logger.info("%s", buffer.getvalue().rstrip())
    else:
        Console().print(content)


def snapshot(source: str | Path, output_dir: str | Path) -> Path:
    """Copy project code and configuration into a new snapshot directory.

    Args:
        source: Local project directory. Includes Python, notebooks, scripts, native
            sources, JSON, YAML, TOML, INI, CFG, text, Markdown and lock files.
        output_dir: Parent of snapshot, snapshot-2, etc. Use a dedicated output
            subdirectory to exclude all run artifacts. Hidden files, symlinks,
            caches and previous snapshot directories are skipped.

    Returns:
        Absolute directory containing the copied files in their original layout.
        Prints a camera message after success. File contents are copied verbatim,
        so check for embedded secrets and notebook outputs before sharing.
    """
    root = Path(source).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "snapshot"
    index = 1
    while destination.exists() or destination.is_symlink():
        index += 1
        destination = output / f"snapshot-{index}"

    count = 0
    with TemporaryDirectory(dir=output, prefix=".snapshot-") as tmp:
        staged = Path(tmp) / "files"
        for path in _files(root, output):
            target = staged / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, target)
            count += 1
        if not count:
            raise ValueError(f"No supported project files in {root}")
        staged.rename(destination)

    from rich.text import Text

    _report(
        Text.assemble(
            ("📷 Snapshot saved ", "bold green"), f"({count} files)  ", (str(destination), "cyan")
        )
    )
    return destination
