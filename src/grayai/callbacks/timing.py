"""GrayAI callbacks timing utilities."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from .logging import ProgressBar as ProgressBar


class Timer:
    """Start with start() and get elapsed seconds from stop(). Uses a monotonic clock by default.

    Args:
        clock: Zero-argument clock returning a time reading in seconds.
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self.clock = clock
        self.started: float | None = None

    def start(self) -> None:
        """Start timing a new interval.

        Returns:
            None. Sets or replaces the start time.
        """
        self.started = self.clock()

    def stop(self) -> float:
        """End the current timing interval.

        Returns:
            Elapsed seconds as a float. Clears the start time and requires another start before
            reuse.
        """
        if self.started is None:
            raise RuntimeError("timer has not started")
        elapsed = self.clock() - self.started
        self.started = None
        return elapsed


class ProfilerCallback:
    """Start, advance and stop a supplied profiler over a step window. Call close() on early exit.

    Args:
        profiler: Profiler exposing start(), step() and stop().
        start: Nonnegative step index at which profiling starts.
        stop: Exclusive end of the profiling window, greater than start.
    """

    def __init__(self, profiler: Any, start: int, stop: int):
        if not 0 <= start < stop:
            raise ValueError("invalid profiler window")
        self.profiler, self.start, self.stop = profiler, start, stop
        self.running = False

    def step(self, index: int) -> None:
        """Process one profiler step.

        Args:
            index: Current step index used to decide when to collect measurements.

        Returns:
            None. Starts, advances or stops the supplied profiler according to its window.
        """
        if index >= self.stop:
            self.close()
        elif index == self.start and not self.running:
            self.profiler.start()
            self.running = True
        elif self.running:
            self.profiler.step()

    def close(self) -> None:
        """Close the profiling window.

        Returns:
            None. Stops profiling if active and clears the running flag.
        """
        if self.running:
            self.profiler.stop()
        self.running = False
