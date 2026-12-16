"""GrayAI io serialization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from grayai.utils import optional

from .files import atomic_path

PathLike = str | Path


def write_json(path: PathLike, value: Any) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_json(path: PathLike) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_config(path: PathLike, config: dict[str, Any]) -> None:
    if Path(path).suffix.lower() == ".json":
        return write_json(path, config)
    if Path(path).suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("expected JSON or YAML")
    with atomic_path(path) as tmp:
        tmp.write_text(optional("yaml", "yaml").safe_dump(config), encoding="utf-8")


def load_config(path: PathLike) -> dict[str, Any]:
    ext = Path(path).suffix.lower()
    if ext not in (".json", ".yaml", ".yml"):
        raise ValueError("expected JSON or YAML")
    result = (
        read_json(path)
        if ext == ".json"
        else optional("yaml", "yaml").safe_load(Path(path).read_text(encoding="utf-8"))
    )
    if not isinstance(result, dict):
        raise ValueError("expected a mapping")
    return result


def read_image(path: PathLike) -> Any:
    with optional("PIL.Image", "vision").open(path) as img:
        return img.copy()


def write_image(path: PathLike, image: Any) -> None:
    with atomic_path(path) as tmp:
        image.save(tmp)
