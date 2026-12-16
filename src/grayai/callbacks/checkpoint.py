"""GrayAI callbacks checkpoint utilities."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class ModelCheckpoint:
    """Keep the best k scores or latest k steps. Earlier steps win ties.

    Args:
        directory: Directory for checkpoint files named step-{step}.pt.
        mode: Keep the lowest scores with min, the highest with max, or the latest steps with
            last.
        k: Maximum number of checkpoints to keep, at least one.
        writer: Required function that writes state to the given path, called as
            writer(path, state, step=step). Create the parent directory if needed.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        mode: str = "min",
        k: int = 1,
        writer: Callable,
    ):
        if mode not in {"min", "max", "last"} or k < 1:
            raise ValueError("invalid policy")
        self.directory = Path(directory)
        self.mode, self.k, self.writer = mode, k, writer
        self.reset()

    def reset(self) -> None:
        """Forget retained checkpoints.

        Returns:
            None. Clears the in-memory scores and leaves saved files intact.
        """
        self.kept: dict[int, float] = {}

    def state_dict(self) -> dict[str, Any]:
        """Export the checkpoint policy and scores.

        Returns:
            A dictionary containing mode, k and a copy of the retained step-to-score mapping
            kept.
        """
        return {"mode": self.mode, "k": self.k, "kept": self.kept.copy()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore scores for the same retention policy.

        Args:
            state: State returned by state_dict() from an instance with matching settings.

        Returns:
            None. Replaces the retained scores without loading any model weights.
        """
        kept = state["kept"]
        if (
            (state["mode"], state["k"]) != (self.mode, self.k)
            or len(kept) > self.k
            or any(not isinstance(i, int) or i < 0 or not math.isfinite(v) for i, v in kept.items())
        ):
            raise ValueError("bad checkpoint policy")
        self.kept = kept.copy()

    def step(self, value: float, step: int, state: Callable[[], dict[str, Any]]) -> Path | None:
        """Save a qualifying checkpoint.

        Args:
            value: Finite metric value from the current validation check.
            step: Nonnegative training step distinct from the retained steps.
            state: Zero-argument function returning the training state dictionary only when a
                save is needed.

        Returns:
            The saved Path if retained, otherwise None. A successful save removes files displaced
            from the retained set.
        """
        if step < 0 or step in self.kept or not math.isfinite(value):
            raise ValueError("invalid step or score")
        scores = {**self.kept, step: value}

        def order(i: int) -> tuple[float, int]:
            return (
                -i if self.mode == "last" else scores[i] if self.mode == "min" else -scores[i],
                i,
            )

        keep = sorted(scores, key=order)[: self.k]
        if step not in keep:
            return None
        path = self.directory / f"step-{step}.pt"
        if path.exists():
            raise FileExistsError(path)
        self.writer(path, state(), step=step)
        self.kept = {i: scores[i] for i in keep}
        for old in scores.keys() - self.kept.keys():
            (self.directory / f"step-{old}.pt").unlink(missing_ok=True)
        return path


class OnExceptionCheckpoint:
    """Attempt a recovery save on exceptions inside capture. Inspect save_error for writer failures.
    The original exception propagates.

    Args:
        path: Checkpoint file to write if an exception occurs.
        writer: Required function that writes state to the given path, called as
            writer(path, state, step=step). Create the parent directory if needed.
    """

    def __init__(self, path: str | Path, writer: Callable):
        self.path, self.writer = path, writer
        self.save_error: Exception | None = None

    @contextmanager
    def capture(self, state: Callable[[], dict[str, Any]], *, step: int) -> Iterator[None]:
        """Protect a block with exception checkpointing.

        Args:
            state: Zero-argument function returning the training state dictionary only when a
                save is needed.
            step: Training step to store with the exception checkpoint.

        Yields:
            None. On failure, attempts to save state and re-raises the original exception. A
            writer failure is recorded in save_error.
        """
        self.save_error = None
        try:
            yield
        except Exception:
            try:
                self.writer(self.path, state(), step=step)
            except Exception as exc:
                self.save_error = exc
            raise
