from __future__ import annotations

import time
from collections.abc import Callable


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
