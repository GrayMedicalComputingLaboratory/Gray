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
        """Apply the averaging schedule to one optimizer update.

        Args:
            state: Current model tensors. Keys, shapes, dtypes and devices must match across
                updates.
            index: Optimizer update index. Indices of applied updates must strictly increase.
            skipped: Set when the optimizer skipped the update to leave the average and last
                index unchanged.

        Returns:
            True if this snapshot was averaged. Skipped updates and indices outside the schedule
            return False.
        """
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
        """Restart averaging.

        Returns:
            None. Clears the averages and sets the last index to -1.
        """
        self.average.reset()
        self.last = -1

    def state_dict(self) -> dict[str, Any]:
        """Export the schedule and accumulated tensors.

        Returns:
            A dictionary containing start, every, last and the nested average state.
        """
        return {
            "start": self.start,
            "every": self.every,
            "last": self.last,
            "average": self.average.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Resume a matching schedule.

        Args:
            state: State returned by state_dict() from an instance with matching settings.

        Returns:
            None. Restores the averages and last update index in place.
        """
        if (
            (self.start, self.every) != (state["start"], state["every"])
            or not isinstance(state["last"], int)
            or state["last"] < -1
        ):
            raise ValueError("invalid cadence")
        self.average.load_state_dict(state["average"])
        self.last = state["last"]


class ModelEMACallback(_AverageCallback):
    """Update the exponential moving average on the specified cadence. Pass skipped=True for a
    skipped optimizer update.

    Args:
        decay: Weight of the previous average in [0, 1). Larger values smooth updates more.
        start: Zero-based index of the first update to average.
        every: Positive interval between samples, counted from start.
    """

    def __init__(self, decay: float = 0.999, *, start: int = 0, every: int = 1):
        super().__init__(decay, start, every)


class SWACallback(_AverageCallback):
    """Average tensor snapshots with equal weights every specified interval starting at start.

    Args:
        start: Zero-based index of the first update to average.
        every: Positive interval between samples, counted from start.
    """

    def __init__(self, *, start: int = 0, every: int = 1):
        super().__init__(None, start, every)
