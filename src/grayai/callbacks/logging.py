"""GrayAI callbacks logging utilities."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from grayai.utils import optional


class CSVLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step: int, values: dict[str, float]) -> None:
        if "step" in values:
            raise ValueError("reserved step")
        fields = ["step", *sorted(values)]
        with self.path.open("a+", encoding="utf-8", newline="") as stream:
            stream.seek(0)
            header = next(csv.reader(stream), None)
            if header is not None and header != fields:
                raise ValueError("CSV schema mismatch")
            stream.seek(0, 2)
            writer = csv.DictWriter(stream, fieldnames=fields)
            if header is None:
                writer.writeheader()
            writer.writerow(dict(step=step, **values))


class TensorBoardLogger:
    def __init__(self, directory: str | None = None, *, writer: Any = None):
        self.owned = writer is None
        if self.owned:
            optional("tensorboard", "tensorboard")
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(directory)
        self.writer = writer

    def log(self, step: int, values: dict[str, float]) -> None:
        for name, value in values.items():
            self.writer.add_scalar(name, value, step)

    def close(self) -> None:
        self.writer.flush()
        if self.owned:
            self.writer.close()


class WandBLogger:
    def __init__(self, run: Any):
        if run is None:
            raise ValueError("supply an existing run")
        self.run = run

    def log(self, step: int, values: dict[str, float]) -> None:
        self.run.log(values, step=step)
