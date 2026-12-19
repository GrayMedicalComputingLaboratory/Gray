"""Training loggers, configuration display, progress and model summary."""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import sys
from argparse import Namespace
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import import_module
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import torch

if TYPE_CHECKING:
    from rich.tree import Tree

__all__ = [
    "CSVLogger",
    "ProgressBar",
    "RichModelSummary",
    "SwanLabLogger",
    "TensorBoardLogger",
    "WandBLogger",
    "load_config",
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


def _log_report(console: Any, content: Any) -> None:
    """Mirror permanent output to the job log without terminal escape sequences."""
    plain = None
    for handler in logging.getLogger().handlers:
        if (
            isinstance(handler, logging.FileHandler)
            and handler.name == "file"
            and handler.stream is not console.file
            and handler.level <= logging.INFO
        ):
            if plain is None:
                if hasattr(content, "plain"):
                    plain = content.plain
                else:
                    buffer = StringIO()
                    import_module("rich.console").Console(
                        file=buffer,
                        width=console.width,
                        force_terminal=False,
                        color_system=None,
                        legacy_windows=console.legacy_windows,
                    ).print(content)
                    plain = buffer.getvalue().rstrip("\n")
            handler.handle(logging.LogRecord(__name__, logging.INFO, __file__, 0, plain, (), None))


_CONFIG = {".json", ".yaml", ".yml"}
_SECRET = re.compile(
    r"password|passwd|secrets?|token$|api[_-]?key|private[_-]?key|credentials?", re.I
)


def _config_files(root: Path) -> Iterator[Path]:
    def fail(error: OSError) -> None:
        raise error

    skip = {"__pycache__", "venv", "node_modules", "dist", "build", "wandb", "swanlog"}
    for folder, dirs, names in os.walk(root, onerror=fail):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in skip)
        for name in sorted(names):
            path = Path(folder) / name
            if name.startswith(".") or path.suffix.lower() not in _CONFIG:
                continue
            if not _SECRET.fullmatch(path.stem) and not path.is_symlink() and path.is_file():
                yield path


def _read_config(path: Path) -> Any:
    with path.open(encoding="utf-8-sig") as file:
        if path.suffix.lower() == ".json":
            return json.load(file)
        import yaml

        return yaml.safe_load(file)


def _display_value(data: Any, parents: set[int]) -> Any:
    if id(data) in parents:
        raise ValueError("Circular configuration")
    parents = parents | {id(data)}
    if isinstance(data, Mapping):
        return {
            str(k): "***" if _SECRET.search(str(k)) else _display_value(v, parents)
            for k, v in data.items()
        }
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        return [_display_value(item, parents) for item in data]
    if data is None or type(data) in (str, int, float, bool):
        return data
    return str(data)


def _config_branch(tree: Tree, data: Any) -> None:
    import yaml
    from rich.highlighter import ReprHighlighter
    from rich.syntax import Syntax

    if isinstance(data, (dict, list)) and data:
        block = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
        tree.add(Syntax(block, "yaml", background_color="default", word_wrap=True))
    else:
        tree.add(ReprHighlighter()(str(data)))


def load_config(config: Mapping[str, Any] | Namespace | str | Path) -> None:
    """Show a CONFIG tree with a highlighted YAML block for each top-level group.

    Args:
        config: Mapping, argparse.Namespace, UTF-8 JSON/YAML file or directory of
            configuration files. Directory entries are grouped by relative path,
            without merging keys. YAML is read with safe_load.

    Returns:
        None. Displays keys and values, masking common credential fields in the
        display only. Raises ValueError for unsupported files or empty directories.
    """
    from rich.console import Console
    from rich.text import Text
    from rich.tree import Tree

    tree = Tree(Text("🧾 CONFIG", style="bold bright_magenta"), guide_style="dim")
    if isinstance(config, Namespace):
        config = vars(config)
    if not isinstance(config, Mapping):
        path = Path(config).resolve(strict=True)
        if path.is_dir():
            for file in _config_files(path):
                label = Text(file.relative_to(path).as_posix(), "bold yellow")
                _config_branch(tree.add(label), _display_value(_read_config(file), set()))
            if not tree.children:
                raise ValueError(f"No JSON or YAML files in {path}")
        elif path.suffix.lower() not in _CONFIG:
            raise ValueError("Expected a JSON or YAML file")
        else:
            config = _read_config(path)
    if not tree.children:
        data = _display_value(config, set())
        if isinstance(data, dict) and data:
            for key, value in data.items():
                _config_branch(tree.add(Text(key, "bold cyan")), value)
        else:
            _config_branch(tree, data)
    console = Console()
    console.print(tree)
    _log_report(console, tree)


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
            epoch: Zero-based epoch index, displayed starting at one.
            total: Total epochs planned for this training run.
            lr: Learning rate shown in the epoch summary.

        Returns:
            None. Sets the epoch label and learning rate and clears previous scores.
        """
        self.close()
        self._epoch = f"Epoch {epoch + 1:02d}/{total:02d}"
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


class RichModelSummary:
    """Show per-module parameter counts and a deduplicated model total.

    Args:
        max_depth: Number of module levels to display. Use 1 for direct children, 0 for the total
            alone, or a negative value for all levels.
        console: Rich Console for the table. Omit to use the default Rich console.
    """

    def __init__(self, max_depth: int = 1, *, console: Any = None):
        self.max_depth = max_depth
        self.console = console

    def show(self, model: torch.nn.Module) -> None:
        """Include frozen parameters and count shared weights once in the total.

        Args:
            model: PyTorch model to inspect. Each row includes the module’s descendants. No
                forward pass is needed.

        Returns:
            None. Prints a layer table and the total parameter count, mirroring it to the
            configured job log.
        """
        console = self.console if self.console is not None else import_module("rich").get_console()
        table = import_module("rich.table").Table(
            title="🧠 Model Summary", header_style="bold bright_cyan"
        )
        text = import_module("rich.text").Text
        table.add_column("Layer")
        table.add_column("Type")
        table.add_column("Parameters", justify="right", no_wrap=True)

        def count(module: torch.nn.Module) -> str:
            return f"{sum(p.numel() for p in module.parameters()):,}"

        for name, module in model.named_modules():
            if name and (self.max_depth < 0 or name.count(".") < self.max_depth):
                table.add_row(text(name), text(type(module).__name__), count(module))
        table.add_section()
        table.add_row("Total", "", count(model), style="bold bright_yellow")
        console.print(table)
        _log_report(console, table)
