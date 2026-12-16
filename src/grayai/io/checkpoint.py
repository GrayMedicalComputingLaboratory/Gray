"""GrayAI io checkpoint utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .files import atomic_path

PathLike = str | Path


def save_checkpoint(path: PathLike, state: dict[str, Any], *, step: int = 0) -> None:
    """Atomically save a versioned GrayAI checkpoint with a nonnegative step and state mapping.

    Args:
        path: Destination file for the GrayAI checkpoint.
        state: Training state dictionary, for example model weights and optimizer state.
        step: Nonnegative training step stored in the checkpoint.

    Returns:
        None. Writes the state and step together with GrayAI format and version metadata.
    """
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
    """Load a trusted GrayAI checkpoint onto the specified device and return the full record
    including step and state.

    Args:
        path: GrayAI checkpoint file created by save_checkpoint.
        device: Device to map tensors to when loading, such as cpu or cuda:0.

    Returns:
        A validated dictionary with format, schema, producer, step and state. The saved payload
        is under state.
    """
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
    """Save a mapping of named tensors as a standalone weights file.

    Args:
        path: Destination file for model weights.
        state: String names mapped to tensors, such as model.state_dict().

    Returns:
        None. Writes the named tensors to the destination.
    """
    with atomic_path(path) as tmp:
        torch.save(_weights(state), tmp)


def load_weights(
    path: PathLike, *, device: str = "cpu", shapes: dict[str, tuple[int, ...]] | None = None
) -> dict[str, torch.Tensor]:
    """Load named tensors onto a target device and optionally check their names and shapes.

    Args:
        path: Weights file containing a mapping of names to tensors.
        device: Device to map tensors to when loading, such as cpu or cuda:0.
        shapes: Complete expected mapping of weight names to shapes. Both keys and shapes must
            match if supplied.

    Returns:
        A dictionary mapping weight names to tensors on the requested device.
    """
    result = _weights(torch.load(path, map_location=device, weights_only=True))
    if shapes is not None and shapes != {k: tuple(v.shape) for k, v in result.items()}:
        raise ValueError("weight keys or shapes mismatch")
    return result
