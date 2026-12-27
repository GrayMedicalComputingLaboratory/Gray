"""Shared validation and strict comparison for monitored metrics."""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from torch import Tensor


def metric_value(value: float | Tensor, name: str) -> float:
    """Convert a single real metric to a finite float without retaining gradients."""
    if not isinstance(value, Real):
        from torch import Tensor

        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a number")
        if value.numel() != 1:
            raise ValueError(f"{name} must contain exactly one value")
        value = value.detach().item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def validate_monitor(mode: str, min_delta: float) -> float:
    """Validate the comparison direction and return the absolute threshold."""
    if mode not in ("min", "max"):
        raise ValueError("mode must be 'min' or 'max'")
    delta = metric_value(min_delta, "min_delta")
    if delta < 0:
        raise ValueError("min_delta must be finite and non-negative")
    return delta


def improved(value: float, best: float | None, mode: Literal["min", "max"], delta: float) -> bool:
    """Keep the previous best on ties and changes exactly at the threshold."""
    if best is None:
        return True
    return value < best - delta if mode == "min" else value > best + delta
