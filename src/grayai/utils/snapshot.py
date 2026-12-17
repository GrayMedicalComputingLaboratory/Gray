"""Capture local source files and display experiment settings."""

from __future__ import annotations

import json
import logging
import os
import re
from argparse import Namespace
from collections.abc import Iterator, Mapping
from io import StringIO
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from typing import Any

from rich.console import Console
from rich.highlighter import ReprHighlighter
from rich.text import Text
from rich.tree import Tree

_CONFIG = {".json", ".yaml", ".yml"}
_SOURCE = _CONFIG | {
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


def _files(root: Path, suffixes: set[str], exclude: Path | None = None) -> Iterator[Path]:
    def fail(error: OSError) -> None:
        raise error

    for folder, dirs, names in os.walk(root, onerror=fail):
        base = Path(folder)
        dirs[:] = sorted(
            name
            for name in dirs
            if not name.startswith(".")
            and name not in _SKIP
            and (exclude is None or not re.fullmatch(r"snapshot(?:-\d+)?", name))
            and not (base / name).is_symlink()
            and base / name != exclude
        )
        for name in sorted(names):
            path = base / name
            if name.startswith(".") or path.suffix.lower() not in suffixes:
                continue
            if not _SECRET.fullmatch(path.stem) and not path.is_symlink() and path.is_file():
                yield path


def _report(content: Tree | Text) -> None:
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
        for path in _files(root, _SOURCE, output):
            target = staged / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, target)
            count += 1
        if not count:
            raise ValueError(f"No supported project files in {root}")
        staged.rename(destination)

    _report(
        Text.assemble(
            ("📷 Snapshot saved ", "bold green"), f"({count} files)  ", (str(destination), "cyan")
        )
    )
    return destination


def _read(path: Path) -> Any:
    with path.open(encoding="utf-8-sig") as file:
        if path.suffix.lower() == ".json":
            return json.load(file)
        import yaml

        return yaml.safe_load(file)


def _branch(tree: Tree, data: Any, parents: set[int]) -> None:
    if id(data) in parents:
        raise ValueError("Circular configuration")
    if not isinstance(data, (Mapping, list, tuple)) or not data:
        tree.add(ReprHighlighter()(repr(data)))
        return
    parents = parents | {id(data)}
    items = data.items() if isinstance(data, Mapping) else enumerate(data)
    for key, value in items:
        label = Text(str(key))
        label.stylize("bold cyan")
        if _SECRET.search(str(key)):
            value = "***"
        if isinstance(value, (Mapping, list, tuple)) and value:
            _branch(tree.add(label), value, parents)
        else:
            label.append(" = ", style="dim")
            label.append_text(ReprHighlighter()(repr(value)))
            tree.add(label)


def log_config(config: Mapping[str, Any] | Namespace | str | Path) -> None:
    """Show a color-coded configuration tree or send plain text to the active INFO log.

    Args:
        config: Mapping, argparse.Namespace, UTF-8 JSON/YAML file or directory of
            configuration files. Directory entries are grouped by relative path,
            without merging keys. YAML is read with safe_load.

    Returns:
        None. Displays keys and values, masking common credential fields in the
        display only. Raises ValueError for unsupported files or empty directories.
    """
    tree = Tree(Text("⚙ Configuration", style="bold bright_magenta"), guide_style="dim")
    if isinstance(config, (Namespace, Mapping)):
        _branch(tree, vars(config) if isinstance(config, Namespace) else config, set())
    else:
        path = Path(config).resolve(strict=True)
        if path.is_dir():
            files = list(_files(path, _CONFIG))
        elif path.suffix.lower() in _CONFIG:
            files = [path]
        else:
            raise ValueError("Expected a JSON or YAML file")
        if not files:
            raise ValueError(f"No JSON or YAML files in {path}")
        for file in files:
            name = file.relative_to(path) if path.is_dir() else file.name
            _branch(tree.add(Text(str(name), "bold yellow")), _read(file), set())
    _report(tree)
