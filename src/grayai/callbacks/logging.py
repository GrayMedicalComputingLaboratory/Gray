"""Training loggers, progress display and model summary."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

from .progress_bar import ProgressBar
from .rich_model_summary import RichModelSummary

__all__ = [
    "CSVLogger",
    "ProgressBar",
    "RichModelSummary",
    "SwanLabLogger",
    "TensorBoardLogger",
    "WandBLogger",
]


class CSVLogger:
    """Append a step and named scalars to CSV. Columns must stay consistent. The step column is
    reserved.

    Args:
        path: CSV file for training steps and metrics.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step: int, values: dict[str, float]) -> None:
        """Log one step to CSV.

        Args:
            step: Global step used to align this set of metrics across logs.
            values: Scalar values keyed by metric name, for example {'loss': 0.21}.

        Returns:
            None. Appends a row and writes a header for a new file.
        """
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


class SwanLabLogger:
    """Log metrics to a supplied SwanLab run or create an offline run by default.

    Args:
        run: Existing SwanLab run managed by the caller. Omit init_options when supplying a run.
        **init_options: Options for swanlab.init, such as project. The default mode is offline.
    """

    def __init__(self, run: Any = None, **init_options: Any):
        if run is not None and init_options:
            raise ValueError("supply either a run or SwanLab initialization options")
        self.owned = run is None
        if run is None:
            init_options.setdefault("mode", "offline")
            run = import_module("swanlab").init(**init_options)
        self.run = run
        self._last_epoch_step: int | None = None
        self._closed = False

    def log(self, step: int, values: Mapping[str, float]) -> None:
        """Allow training and validation to share a step without duplicating epoch.

        Args:
            step: Global step used to align this set of metrics across logs.
            values: Scalar values keyed by metric name, for example {'loss': 0.21}.

        Returns:
            None. Forwards values to the run, logging epoch at most once per step.
        """
        if self._closed:
            raise RuntimeError("SwanLabLogger is closed")
        metrics = dict(values)
        if self._last_epoch_step == step:
            metrics.pop("epoch", None)
        if metrics:
            self.run.log(metrics, step=step)
            if "epoch" in metrics:
                self._last_epoch_step = step

    def close(self) -> None:
        """Finish only runs created by this logger.

        Returns:
            None. A caller-supplied run remains open.
        """
        if self.owned and not self._closed:
            self.run.finish()
        self._closed = True


class TensorBoardLogger:
    """Write scalar events to TensorBoard. close() flushes all writers and closes only owned
    writers.

    Args:
        directory: Log directory used when creating a SummaryWriter.
        writer: Existing writer to reuse. The logger flushes it and leaves closing to the caller.
    """

    def __init__(self, directory: str | None = None, *, writer: Any = None):
        self.owned = writer is None
        if self.owned:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(directory)
        self.writer = writer

    def log(self, step: int, values: dict[str, float]) -> None:
        """Send scalars to TensorBoard.

        Args:
            step: Global step used to align this set of metrics across logs.
            values: Scalar values keyed by metric name, for example {'loss': 0.21}.

        Returns:
            None. Writes one scalar event per key at this step.
        """
        for name, value in values.items():
            self.writer.add_scalar(name, value, step)

    def close(self) -> None:
        """Flush pending events.

        Returns:
            None. Flushes the writer and closes it only if created by this logger.
        """
        self.writer.flush()
        if self.owned:
            self.writer.close()


class WandBLogger:
    """Log scalars to a supplied W&B run. The caller owns login, initialization and shutdown.

    Args:
        run: Initialized Weights & Biases run exposing log.
    """

    def __init__(self, run: Any):
        if run is None:
            raise ValueError("supply an existing run")
        self.run = run

    def log(self, step: int, values: dict[str, float]) -> None:
        """Send one step to W&B.

        Args:
            step: Global step used to align this set of metrics across logs.
            values: Scalar values keyed by metric name, for example {'loss': 0.21}.

        Returns:
            None. Sends the values to the supplied run at this step.
        """
        self.run.log(values, step=step)
