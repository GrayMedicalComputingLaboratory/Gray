"""GrayAI io serialization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from grayai.utils import optional

from .files import atomic_path

PathLike = str | Path


def write_json(path: PathLike, value: Any) -> None:
    """Write UTF-8 JSON atomically, rejecting NaN and infinity.

    Args:
        path: Destination file for UTF-8 JSON data.
        value: JSON-serializable value without NaN or infinities.

    Returns:
        None. Replaces the destination with the encoded JSON after a successful write.
    """
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_json(path: PathLike) -> Any:
    """Read and decode a UTF-8 JSON file.

    Args:
        path: UTF-8 JSON file to parse.

    Returns:
        The decoded Python value, such as a dict, list, scalar or None for JSON null.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_config(path: PathLike, config: dict[str, Any]) -> None:
    """Save configuration as JSON or YAML by extension. YAML support requires the yaml extra.

    Args:
        path: Destination with a .json, .yaml or .yml extension selecting the format.
        config: Configuration dictionary to serialize in the selected format.

    Returns:
        None. Writes the configuration to the requested file.
    """
    if Path(path).suffix.lower() == ".json":
        return write_json(path, config)
    if Path(path).suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("expected JSON or YAML")
    with atomic_path(path) as tmp:
        tmp.write_text(optional("yaml", "yaml").safe_dump(config), encoding="utf-8")


def load_config(path: PathLike) -> dict[str, Any]:
    """Read a JSON or YAML configuration by file extension. The root must be a mapping.

    Args:
        path: Configuration file ending in .json, .yaml or .yml with a mapping at its root.

    Returns:
        A Python dictionary containing the decoded configuration.
    """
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
    """Read an image with Pillow and return an independent copy. Requires the vision extra.

    Args:
        path: Path to an image readable by Pillow.

    Returns:
        A Pillow Image independent of the closed source file.
    """
    with optional("PIL.Image", "vision").open(path) as img:
        return img.copy()


def write_image(path: PathLike, image: Any) -> None:
    """Use the image’s save method to write the destination atomically.

    Args:
        path: Output image path with an extension identifying the format.
        image: Image object implementing save(path), such as a Pillow image.

    Returns:
        None. Saves the image at the destination path.
    """
    with atomic_path(path) as tmp:
        image.save(tmp)
