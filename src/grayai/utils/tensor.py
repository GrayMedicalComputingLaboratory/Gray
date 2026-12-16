"""GrayAI utils tensor utilities."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from .device import resolve_device as resolve_device
from .environment import optional


def map_tensors(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, dict):
        return {k: map_tensors(v, fn) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        items = [map_tensors(v, fn) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    return value


def tensor_to_numpy(x: torch.Tensor) -> Any:
    optional("numpy", "numpy")
    return x.detach().cpu().numpy().copy()


def require_tensor(value: Any, *, ndim: int | None = None) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError("expected tensor")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"expected {ndim} dimensions")
    return value
