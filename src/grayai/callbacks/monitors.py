"""GrayAI callbacks monitors utilities."""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

import torch

from grayai.optim import gradient_norms
from grayai.profiling import memory_stats


class LearningRateMonitor:
    def step(self, optimizer: torch.optim.Optimizer) -> dict[str, float]:
        return {f"group_{i}": float(g["lr"]) for i, g in enumerate(optimizer.param_groups)}


class GradientMonitor:
    def step(self, named: Iterable[tuple[str, torch.Tensor]]) -> dict[str, float | None]:
        return gradient_norms(named)


class DeviceStatsMonitor:
    def __init__(self, device: str = "cpu", every: int = 1):
        if every < 1:
            raise ValueError("invalid interval")
        self.device, self.every = device, every

    def step(self, index: int) -> dict[str, Any] | None:
        if index % self.every:
            return None
        return dict(time=time.time(), **memory_stats(self.device))


class TerminateOnNaN:
    def step(self, value: float | torch.Tensor, *, raise_error: bool = False) -> bool:
        invalid = not bool(torch.as_tensor(value).isfinite().all())
        if invalid and raise_error:
            raise FloatingPointError("nonfinite observation")
        return invalid
