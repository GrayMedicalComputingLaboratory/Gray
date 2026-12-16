"""GrayAI utils tensor utilities."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from .device import resolve_device as resolve_device
from .environment import optional


def map_tensors(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Apply a supplied function recursively to tensors in nested containers.

    Args:
        value: Tensor or nested dictionaries, lists and tuples containing tensors. Other values
            pass through unchanged.
        fn: Function applied to each tensor to produce its replacement.

    Returns:
        The result of fn for a tensor, or a nested structure with each tensor replaced by its
        result. Other leaves pass through unchanged.
    """
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, dict):
        return {k: map_tensors(v, fn) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        items = [map_tensors(v, fn) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    return value


def tensor_to_numpy(x: torch.Tensor) -> Any:
    """Detach the tensor, move it to CPU and return an independent NumPy array copy.

    Args:
        x: Input tensor to detach, move to CPU and copy into a NumPy array.

    Returns:
        An independent CPU NumPy array with the input shape and no gradient history.
    """
    optional("numpy", "numpy")
    return x.detach().cpu().numpy().copy()


def require_tensor(value: Any, *, ndim: int | None = None) -> torch.Tensor:
    """Validate a tensor and optionally its number of dimensions, then return it unchanged.

    Args:
        value: Object to validate as a torch.Tensor.
        ndim: Required tensor rank. Omit to check only the type.

    Returns:
        The original tensor after type and optional rank checks, without copying or casting.
    """
    if not isinstance(value, torch.Tensor):
        raise TypeError("expected tensor")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"expected {ndim} dimensions")
    return value
