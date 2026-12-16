"""Lightweight running averages for scalar training logs."""

from __future__ import annotations

import math

from torch import Tensor, nn


class AverageMeter:
    """Track a scalar and its sample-weighted mean. Empty meters have average zero."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Clear all observations.

        Returns:
            None. Sets val, sum, count and avg to zero.
        """
        self.val = self.sum = self.avg = 0.0
        self.count = 0

    def update(self, value: float | Tensor, n: int = 1) -> None:
        """Record a scalar with its sample count.

        Args:
            value: Finite scalar observation or batch mean.
            n: Positive integer weight. Use the batch size for batch means.

        Returns:
            None. Sets val and adds value * n to sum and n to count, then recomputes avg.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        scalar = float(value.detach().item() if isinstance(value, Tensor) else value)
        if not math.isfinite(scalar):
            raise ValueError("expected a finite scalar")
        self.val = scalar
        self.sum += scalar * n
        self.count += n
        self.avg = self.sum / self.count

    def compute(self) -> float:
        """Read the current mean without resetting the meter.

        Returns:
            The weighted mean as a float, or 0.0 before the first update.
        """
        return self.avg


def freeze(module: nn.Module) -> nn.Module:
    """Disable parameter gradients and discard stale gradients. Preserve module mode.

    Args:
        module: Module to modify in place, including its children. The same module is returned.

    Returns:
        The same module with requires_grad=False and grad=None on every parameter. Training mode
        is preserved.
    """
    module.requires_grad_(False)
    for param in module.parameters():
        param.grad = None
    return module


def unfreeze(module: nn.Module) -> nn.Module:
    """Enable gradients on all parameters in the supplied module.

    Args:
        module: Module to modify in place, including its children. The same module is returned.

    Returns:
        The same module with requires_grad=True on every parameter. Optimizer groups and training
        mode are unchanged.
    """
    return module.requires_grad_(True)
