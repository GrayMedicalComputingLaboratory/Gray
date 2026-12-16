"""GrayAI callbacks monitors utilities."""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

import torch

from grayai.optim import gradient_norms
from grayai.profiling import memory_stats


class LearningRateMonitor:
    """Read current learning rates into a dictionary keyed by optimizer group index."""

    def step(self, optimizer: torch.optim.Optimizer) -> dict[str, float]:
        """Read optimizer group learning rates.

        Args:
            optimizer: Optimizer whose parameter groups supply current learning rates.

        Returns:
            A dictionary of current learning rates keyed by group_0, group_1 and so on.
        """
        return {f"group_{i}": float(g["lr"]) for i, g in enumerate(optimizer.param_groups)}


class GradientMonitor:
    """Read gradient norms by parameter name without changing them. Missing gradients yield None."""

    def step(self, named: Iterable[tuple[str, torch.Tensor]]) -> dict[str, float | None]:
        """Read the current gradient norms.

        Args:
            named: Name and parameter pairs such as model.named_parameters(). Gradients are read
                from .grad.

        Returns:
            A dictionary mapping parameter names to gradient L2 norms, or None for absent
            gradients.
        """
        return gradient_norms(named)


class DeviceStatsMonitor:
    """Sample timestamps and memory in bytes at a fixed interval. CPU readings require the profiling
    extra. Other steps return None.

    Args:
        device: Device to query for memory usage, such as cpu or cuda:0.
        every: Positive sampling interval. Samples are taken at multiples of this step count.
    """

    def __init__(self, device: str = "cpu", every: int = 1):
        if every < 1:
            raise ValueError("invalid interval")
        self.device, self.every = device, every

    def step(self, index: int) -> dict[str, Any] | None:
        """Sample memory on scheduled steps.

        Args:
            index: Current step index used to decide when to collect measurements.

        Returns:
            A dictionary with a Unix timestamp in seconds under time and memory_stats byte
            counts, or None between samples.
        """
        if index % self.every:
            return None
        return dict(time=time.time(), **memory_stats(self.device))


class TerminateOnNaN:
    """Return True for NaN or infinity in a scalar or tensor. Optionally raise a floating-point
    error."""

    def step(self, value: float | torch.Tensor, *, raise_error: bool = False) -> bool:
        """Check a scalar or tensor for NaN and infinity.

        Args:
            value: Scalar or tensor to check. Any NaN or infinity signals a failure.
            raise_error: Raise FloatingPointError on nonfinite values. Otherwise return a Boolean
                flag.

        Returns:
            True if any element is nonfinite, otherwise False. With raise_error=True, a nonfinite
            value raises FloatingPointError.
        """
        invalid = not bool(torch.as_tensor(value).isfinite().all())
        if invalid and raise_error:
            raise FloatingPointError("nonfinite observation")
        return invalid
