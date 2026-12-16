"""GrayAI callbacks timing utilities."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from grayai.utils import optional


class ProgressBar:
    def __init__(self, total: int | None = None, *, enabled: bool = True):
        self.bar = None
        if enabled:
            self.bar = optional("rich.progress", "progress").Progress()
            self.task = self.bar.add_task("Progress", total=total)
            self.bar.start()

    def step(self, completed: int) -> None:
        if self.bar is not None:
            self.bar.update(self.task, completed=completed)

    def close(self) -> None:
        if self.bar is not None:
            self.bar.stop()


class Timer:
    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self.clock = clock
        self.started: float | None = None

    def start(self) -> None:
        self.started = self.clock()

    def stop(self) -> float:
        if self.started is None:
            raise RuntimeError("timer has not started")
        elapsed = self.clock() - self.started
        self.started = None
        return elapsed


class ProfilerCallback:
    def __init__(self, profiler: Any, start: int, stop: int):
        if not 0 <= start < stop:
            raise ValueError("invalid profiler window")
        self.profiler, self.start, self.stop = profiler, start, stop
        self.running = False

    def step(self, index: int) -> None:
        if index >= self.stop:
            self.close()
        elif index == self.start and not self.running:
            self.profiler.start()
            self.running = True
        elif self.running:
            self.profiler.step()

    def close(self) -> None:
        if self.running:
            self.profiler.stop()
        self.running = False
