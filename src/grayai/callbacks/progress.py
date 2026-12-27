"""Training progress display."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any, TypeVar

from ._report import _log_report

_T = TypeVar("_T")


class ProgressBar:
    """Rich training display with one permanent summary per epoch.

    Args:
        total: Total units for manual step calls. Use None to hide the percentage for an unknown
            total.
        enabled: Enable progress and summary output. Disabling it avoids loading Rich.
        objective: Metric name to highlight in red. Use None to disable this emphasis.
        monitor: Metric name to highlight in green. A leading val/ is stripped.
        live: Show live progress. Epoch summaries remain available when disabled.
        console: Rich Console for output. One is created when omitted.
    """

    def __init__(
        self,
        total: int | None = None,
        *,
        enabled: bool = True,
        objective: str | None = "loss",
        monitor: str | None = None,
        live: bool = True,
        console: Any = None,
    ):
        self.total, self.enabled, self.live = total, enabled, live
        self.objective = objective
        self.monitor = monitor.removeprefix("val/") if monitor else None
        self.console = console
        self.bar: Any = None
        self._active = False
        self._displaying = False
        self._parallel = False
        self._epoch = ""
        self._lr = 0.0
        self._results: dict[str, Any] = {}
        if enabled:
            self._rich = import_module("rich.progress")
            self._text = import_module("rich.text").Text
            if console is None:
                self.console = self._rich.Console(highlight=False, markup=False)
            self._prefix = self._text()

    def _progress(self, total: int | None, *, transient: bool):
        rich = self._rich
        return rich.Progress(
            rich.TextColumn("{task.description}", markup=True),
            rich.BarColumn(complete_style="bright_blue", finished_style="bright_green"),
            rich.MofNCompleteColumn(),
            rich.TextColumn(
                "{task.percentage:3.0f}%" if total is not None else "",
                style="bold bright_green",
            ),
            "ETA",
            rich.TimeRemainingColumn(),
            console=self.console,
            transient=transient,
            refresh_per_second=4,
        )

    def _title(self, label: str):
        icon, stage = {"train": ("🚀", "Train"), "val": ("🔍", "Valid")}.get(
            label, ("📊", label.upper())
        )
        title = self._text.assemble(f"{icon} ", self._prefix, (stage, "bold"))
        if self._epoch:
            title.append(" " + self._epoch, style="bold bright_blue")
        return title

    def step(self, completed: int) -> None:
        """Set an absolute count for callers that manage the loop themselves.

        Args:
            completed: Absolute number of units completed so far.

        Returns:
            None. Updates the displayed count when enabled.
        """
        if (
            not self.enabled
            or not self.live
            or self._parallel
            or self._active
            or (self._displaying and not self.console.is_terminal)
        ):
            return
        if self.bar is None:
            self.bar = self._progress(self.total, transient=self._displaying)
            self.task = self.bar.add_task(self._title("train").markup, total=self.total)
            self.bar.start()
        self.bar.update(self.task, completed=completed)

    def close(self) -> None:
        """Close the manual progress bar.

        Returns:
            None. Stops the manual progress display if active.
        """
        if self.bar is not None:
            self.bar.stop()
            self.bar = None

    @contextmanager
    def display(self, fold: int | None = None, parallel: bool = False) -> Iterator[ProgressBar]:
        """Temporarily suppress duplicate epoch details on the console and job log.

        Args:
            fold: Fold number shown in the progress title. Omit to hide the prefix.
            parallel: Suppress live bars when parallel jobs share a terminal.

        Yields:
            This progress bar for the duration of the context. Log filters are restored on exit.
        """
        if not self.enabled:
            yield self
            return
        if self._displaying:
            raise RuntimeError("display already active")
        self.close()
        self._prefix = self._text(
            f"Fold {fold} | " if fold is not None else "", style="bold bright_cyan"
        )
        self._parallel, self._displaying = parallel, True

        def compact(record: logging.LogRecord) -> bool:
            return not getattr(record, "epoch_detail", False)

        handlers = [
            h
            for h in logging.getLogger().handlers
            if isinstance(h, logging.StreamHandler)
            and (
                h.stream in (sys.stdout, sys.stderr, self.console.file)
                or (isinstance(h, logging.FileHandler) and h.name == "file")
            )
        ]
        for handler in handlers:
            handler.addFilter(compact)
        try:
            yield self
        finally:
            for handler in handlers:
                handler.removeFilter(compact)
            self.close()
            self._parallel = self._displaying = False
            self._prefix = self._text()
            self._epoch = ""
            self._results.clear()

    def begin_epoch(self, epoch: int, total: int, lr: float) -> None:
        """Initialize the display for a new epoch.

        Args:
            epoch: Non-negative epoch number, displayed exactly as passed to save().
            total: Total epochs planned for this training run.
            lr: Learning rate shown in the epoch summary.

        Returns:
            None. Sets the epoch label and learning rate and clears previous scores.
        """
        self.close()
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self._epoch = f"Epoch {epoch:02d}/{total:02d}"
        self._lr = lr
        self._results.clear()

    def wrap(self, batches: Iterable[_T], total: int | None, label: str) -> Iterator[_T]:
        """Leave the outer display in place during mid-epoch validation.

        Args:
            batches: Iterable of batches to track and yield unchanged.
            total: Number of batches in this stage. Pass None if unknown.
            label: Progress bar label, such as train or val.

        Yields:
            Each original batch in input order. Progress tracking leaves batch contents
            unchanged.
        """
        if (
            not self.enabled
            or not self.live
            or self._parallel
            or self._active
            or self.bar is not None
            or not self.console.is_terminal
        ):
            yield from batches
            return
        self._active = True
        try:
            with self._progress(total, transient=True) as progress:
                yield from progress.track(
                    batches, total=total, description=self._title(label).markup
                )
        finally:
            self._active = False

    def _report(self, line: Any) -> None:
        self.console.print(line, soft_wrap=True)
        _log_report(self.console, line)

    def record(self, stage: str, scores: Mapping[str, float]) -> None:
        """Report scores for one stage.

        Args:
            stage: Use train or val to collect results for the epoch summary. Other stages print
                immediately.
            scores: Metric names and values. Keys ending in _best are skipped.

        Returns:
            None. Stores train and val scores for the epoch summary and reports other stages
            immediately when enabled.
        """
        if not self.enabled:
            return
        values = self._text()
        for key, value in scores.items():
            if key.endswith("_best"):
                continue
            style = None
            if key == self.objective:
                style = "bold bright_red"
            elif key == self.monitor:
                style = "bold bright_green"
            if values:
                values.append(" ")
            values.append(f"{key}={value:.4f}", style=style)
        if stage in ("train", "val"):
            label = "Train" if stage == "train" else "Valid"
            self._results[stage] = self._text.assemble((label, "bold"), " ", values)
        else:
            self._report(
                self._text.assemble("📊 ", self._prefix, (stage.upper(), "bold"), " | ", values)
            )

    def end_epoch(self, seconds: float, best: bool = False) -> None:
        """Finish the current epoch.

        Args:
            seconds: Elapsed time for the epoch in seconds.
            best: Mark this epoch as the best so far.

        Returns:
            None. Closes the bar and prints the epoch summary when enabled.
        """
        self.close()
        if not self.enabled:
            return
        parts = [self._text.assemble("📈 ", self._prefix, (self._epoch, "bold bright_blue"))]
        parts.extend(self._results[k] for k in ("train", "val") if k in self._results)
        parts.extend(
            [self._text(f"lr={self._lr:g}", style="bright_cyan"), self._text(f"{seconds:.1f}s")]
        )
        if best:
            parts.append(self._text("🏆 Best", style="bold bright_yellow"))
        line = self._text(" | ").join(parts)
        if not best:
            line.append(" |")
        self._report(line)

    def show_checkpoint(self, path: str | Path) -> None:
        """Display a checkpoint location.

        Args:
            path: Checkpoint path to display in the log.

        Returns:
            None. Reports the path without saving a file.
        """
        if self.enabled:
            self._report(
                self._text.assemble(
                    "💾 ", self._prefix, ("Best checkpoint: ", "bold bright_yellow"), str(path)
                )
            )
