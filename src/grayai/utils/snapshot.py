"""Capture local source files and display experiment settings."""

from __future__ import annotations

import json
import logging
import os
import re
from argparse import Namespace
from collections.abc import Iterator, Mapping, Sequence
from io import StringIO
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from typing import Any

from rich.console import Console
from rich.highlighter import ReprHighlighter
from rich.syntax import Syntax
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


def _display_value(data: Any, parents: set[int]) -> Any:
    if id(data) in parents:
        raise ValueError("Circular configuration")
    parents = parents | {id(data)}
    if isinstance(data, Mapping):
        return {
            str(k): "***" if _SECRET.search(str(k)) else _display_value(v, parents)
            for k, v in data.items()
        }
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        return [_display_value(item, parents) for item in data]
    if data is None or type(data) in (str, int, float, bool):
        return data
    return str(data)


def _branch(tree: Tree, data: Any) -> None:
    import yaml

    if isinstance(data, (dict, list)) and data:
        block = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
        tree.add(Syntax(block, "yaml", background_color="default", word_wrap=True))
    else:
        tree.add(ReprHighlighter()(str(data)))


def log_config(config: Mapping[str, Any] | Namespace | str | Path) -> None:
    """Show a CONFIG tree with a highlighted YAML block for each top-level group.

    Args:
        config: Mapping, argparse.Namespace, UTF-8 JSON/YAML file or directory of
            configuration files. Directory entries are grouped by relative path,
            without merging keys. YAML is read with safe_load.

    Returns:
        None. Displays keys and values, masking common credential fields in the
        display only. Raises ValueError for unsupported files or empty directories.
    """
    tree = Tree(Text("CONFIG", style="bold bright_magenta"), guide_style="dim")
    if isinstance(config, Namespace):
        config = vars(config)
    if isinstance(config, Mapping):
        data = _display_value(config, set())
    else:
        path = Path(config).resolve(strict=True)
        if path.is_dir():
            for file in _files(path, _CONFIG):
                label = Text(file.relative_to(path).as_posix(), "bold yellow")
                _branch(tree.add(label), _display_value(_read(file), set()))
            if not tree.children:
                raise ValueError(f"No JSON or YAML files in {path}")
            _report(tree)
            return
        if path.suffix.lower() not in _CONFIG:
            raise ValueError("Expected a JSON or YAML file")
        data = _display_value(_read(path), set())
    if isinstance(data, dict) and data:
        for key, value in data.items():
            _branch(tree.add(Text(key, "bold cyan")), value)
    else:
        _branch(tree, data)
    _report(tree)
