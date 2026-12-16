"""GrayAI callbacks averaging utilities."""

from __future__ import annotations

from typing import Any

import torch

from grayai.optim import SWA, ModelEMA


class _AverageCallback:
    def __init__(self, decay: float | None, start: int, every: int):
        if start < 0 or every < 1:
            raise ValueError("invalid cadence")
        self.average = SWA() if decay is None else ModelEMA(decay)
        self.start, self.every = start, every
        self.last = -1

    def step(self, state: dict[str, torch.Tensor], index: int, *, skipped: bool = False) -> bool:
        if skipped:
            return False
        if index <= self.last:
            raise ValueError("expected increasing update indices")
        due = index >= self.start and (index - self.start) % self.every == 0
        if due:
            self.average.update(state)
        self.last = index
        return due

    def reset(self) -> None:
        self.average.reset()
        self.last = -1

    def state_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "every": self.every,
            "last": self.last,
            "average": self.average.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            (self.start, self.every) != (state["start"], state["every"])
            or not isinstance(state["last"], int)
            or state["last"] < -1
        ):
            raise ValueError("invalid cadence")
        self.average.load_state_dict(state["average"])
        self.last = state["last"]


class ModelEMACallback(_AverageCallback):
    def __init__(self, decay: float = 0.999, *, start: int = 0, every: int = 1):
        super().__init__(decay, start, every)


class SWACallback(_AverageCallback):
    def __init__(self, *, start: int = 0, every: int = 1):
        super().__init__(None, start, every)
