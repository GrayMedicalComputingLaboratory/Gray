"""GrayAI callbacks scheduling utilities."""

from __future__ import annotations

from collections.abc import Callable

import torch


class BatchSizeFinder:
    def find(
        self, trial: Callable[[int], bool], *, low: int = 1, high: int = 128
    ) -> tuple[int | None, dict[int, bool]]:
        """Binary search a monotonic, caller-isolated capacity probe."""
        if not 1 <= low <= high:
            raise ValueError("invalid bounds")
        history = {}
        best = None
        while low <= high:
            mid = (low + high) // 2
            try:
                history[mid] = trial(mid)
            except torch.cuda.OutOfMemoryError:
                history[mid] = False
            if history[mid]:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        return best, history


class GradientAccumulationScheduler:
    def __init__(self, schedule: dict[int, int]):
        if 0 not in schedule or min(schedule) < 0 or min(schedule.values()) < 1:
            raise ValueError("invalid schedule")
        self.schedule = dict(schedule)

    def step(self, window_start: int) -> int:
        """Query only at the start of an accumulation window."""
        return self.schedule[max(i for i in self.schedule if i <= window_start)]
