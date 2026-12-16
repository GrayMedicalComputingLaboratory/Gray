"""GrayAI callbacks scheduling utilities."""

from __future__ import annotations

from collections.abc import Callable

import torch


class BatchSizeFinder:
    """Binary-search an inclusive range for the largest feasible batch. Returns the size and trial
    history. Each trial must restore its own state."""

    def find(
        self, trial: Callable[[int], bool], *, low: int = 1, high: int = 128
    ) -> tuple[int | None, dict[int, bool]]:
        """Binary search a monotonic, caller-isolated capacity probe.

        Args:
            trial: Probe returning whether a batch size fits. Binary search assumes smaller sizes
                also fit.
            low: Smallest batch size to try, at least one.
            high: Largest batch size to try, at least low.

        Returns:
            A pair (largest_feasible_size, history) with each tested size mapped to success or
            failure. The size is None if every trial failed.
        """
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
    """Query the accumulation factor at each window boundary. The schedule must include index zero.

    Args:
        schedule: Map each starting step to a positive accumulation count. Include step zero.
    """

    def __init__(self, schedule: dict[int, int]):
        if 0 not in schedule or min(schedule) < 0 or min(schedule.values()) < 1:
            raise ValueError("invalid schedule")
        self.schedule = dict(schedule)

    def step(self, window_start: int) -> int:
        """Query only at the start of an accumulation window.

        Args:
            window_start: First step of the accumulation window. Uses the latest schedule entry
                at or before it.

        Returns:
            The accumulation factor at the most recent schedule index at or before window_start.
        """
        return self.schedule[max(i for i in self.schedule if i <= window_start)]
