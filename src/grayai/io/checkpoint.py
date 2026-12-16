"""GrayAI io checkpoint utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .files import atomic_path

PathLike = str | Path


def save_checkpoint(path: PathLike, state: dict[str, Any], *, step: int = 0) -> None:
    from importlib.metadata import version

    if step < 0:
        raise ValueError("negative step")
    with atomic_path(path) as tmp:
        torch.save(
            {
                "format": "grayai",
                "schema": 1,
                "producer": version("grayai"),
                "step": step,
                "state": state,
            },
            tmp,
        )


def load_checkpoint(path: PathLike, *, device: str = "cpu") -> dict[str, Any]:
    obj = torch.load(path, map_location=device, weights_only=True)
    if (
        not isinstance(obj, dict)
        or obj.get("format") != "grayai"
        or obj.get("schema") != 1
        or not isinstance(obj.get("state"), dict)
        or not isinstance(obj.get("step"), int)
        or obj["step"] < 0
    ):
        raise ValueError("invalid checkpoint schema")
    return obj


def _weights(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not isinstance(state, dict) or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
    ):
        raise ValueError("expected named tensors")
    return state


def save_weights(path: PathLike, state: dict[str, torch.Tensor]) -> None:
    with atomic_path(path) as tmp:
        torch.save(_weights(state), tmp)


def load_weights(
    path: PathLike, *, device: str = "cpu", shapes: dict[str, tuple[int, ...]] | None = None
) -> dict[str, torch.Tensor]:
    result = _weights(torch.load(path, map_location=device, weights_only=True))
    if shapes is not None and shapes != {k: tuple(v.shape) for k, v in result.items()}:
        raise ValueError("weight keys or shapes mismatch")
    return result
