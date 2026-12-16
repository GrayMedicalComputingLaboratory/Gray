"""GrayAI callbacks checkpoint utilities."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from grayai.io import save_checkpoint


class ModelCheckpoint:
    """Keep the best k scores or latest k steps. Earlier steps win ties."""

    def __init__(
        self,
        directory: str | Path,
        *,
        mode: str = "min",
        k: int = 1,
        writer: Callable = save_checkpoint,
    ):
        if mode not in {"min", "max", "last"} or k < 1:
            raise ValueError("invalid policy")
        self.directory = Path(directory)
        self.mode, self.k, self.writer = mode, k, writer
        self.reset()

    def reset(self) -> None:
        self.kept: dict[int, float] = {}

    def state_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "k": self.k, "kept": self.kept.copy()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        kept = state["kept"]
        if (
            (state["mode"], state["k"]) != (self.mode, self.k)
            or len(kept) > self.k
            or any(not isinstance(i, int) or i < 0 or not math.isfinite(v) for i, v in kept.items())
        ):
            raise ValueError("bad checkpoint policy")
        self.kept = kept.copy()

    def step(self, value: float, step: int, state: Callable[[], dict[str, Any]]) -> Path | None:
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
    def __init__(self, path: str | Path, writer: Callable = save_checkpoint):
        self.path, self.writer = path, writer
        self.save_error: Exception | None = None

    @contextmanager
    def capture(self, state: Callable[[], dict[str, Any]], *, step: int) -> Iterator[None]:
        self.save_error = None
        try:
            yield
        except Exception:
            try:
                self.writer(self.path, state(), step=step)
            except Exception as exc:
                self.save_error = exc
            raise
