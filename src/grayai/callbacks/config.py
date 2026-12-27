"""Display configuration trees."""

from __future__ import annotations

import json
import os
import re
from argparse import Namespace
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rich.tree import Tree

from ._report import _log_report

_CONFIG = {".json", ".yaml", ".yml"}
_SECRET = re.compile(
    r"password|passwd|secrets?|token$|api[_-]?key|private[_-]?key|credentials?", re.I
)


def _config_files(root: Path) -> Iterator[Path]:
    def fail(error: OSError) -> None:
        raise error

    skip = {"__pycache__", "venv", "node_modules", "dist", "build", "wandb", "swanlog"}
    for folder, dirs, names in os.walk(root, onerror=fail):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in skip)
        for name in sorted(names):
            path = Path(folder) / name
            if name.startswith(".") or path.suffix.lower() not in _CONFIG:
                continue
            if not _SECRET.fullmatch(path.stem) and not path.is_symlink() and path.is_file():
                yield path


def _read_config(path: Path) -> Any:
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


def _config_branch(tree: Tree, data: Any) -> None:
    import yaml
    from rich.highlighter import ReprHighlighter
    from rich.syntax import Syntax

    if isinstance(data, (dict, list)) and data:
        block = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
        tree.add(Syntax(block, "yaml", background_color="default", word_wrap=True))
    else:
        tree.add(ReprHighlighter()(str(data)))


def print_config(config: Mapping[str, Any] | Namespace | str | Path) -> None:
    """Show a CONFIG tree with a highlighted YAML block for each top-level group.

    Args:
        config: Mapping, argparse.Namespace, UTF-8 JSON/YAML file or directory of
            configuration files. Directory entries are grouped by relative path,
            without merging keys. YAML is read with safe_load.

    Returns:
        None. Displays keys and values, masking common credential fields in the
        display only. Raises ValueError for unsupported files or empty directories.
    """
    from rich.console import Console
    from rich.text import Text
    from rich.tree import Tree

    tree = Tree(Text("🧾 CONFIG", style="bold bright_magenta"), guide_style="dim")
    if isinstance(config, Namespace):
        config = vars(config)
    if not isinstance(config, Mapping):
        path = Path(config).resolve(strict=True)
        if path.is_dir():
            for file in _config_files(path):
                label = Text(file.relative_to(path).as_posix(), "bold yellow")
                _config_branch(tree.add(label), _display_value(_read_config(file), set()))
            if not tree.children:
                raise ValueError(f"No JSON or YAML files in {path}")
        elif path.suffix.lower() not in _CONFIG:
            raise ValueError("Expected a JSON or YAML file")
        else:
            config = _read_config(path)
    if not tree.children:
        data = _display_value(config, set())
        if isinstance(data, dict) and data:
            for key, value in data.items():
                _config_branch(tree.add(Text(key, "bold cyan")), value)
        else:
            _config_branch(tree, data)
    console = Console()
    console.print(tree)
    _log_report(console, tree)
