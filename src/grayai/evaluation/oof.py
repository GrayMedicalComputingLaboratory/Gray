"""Collect held-out predictions independently of the training loop."""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path
from shutil import copyfile
from statistics import mean, pstdev
from tempfile import TemporaryDirectory
from typing import NamedTuple

import torch
from torch import Tensor


class OOFResult(NamedTuple):
    preds: Tensor
    folds: Tensor
    targets: Tensor | None
    ids: list[str | int] | None


class OOF:
    """Collect predictions from each fold's best model in update order.

    Args:
        output_dir: Destination for oof.csv and oof_summary.csv when calling the instance.
            Defaults to the current directory. Each instance starts a new collection.
        summary: On direct calls and compute(), print counts, fold scores and losses,
            and their unweighted mean and population standard deviation. Missing values
            are excluded independently for each column. Default False.
    """

    def __init__(self, output_dir: str | Path = ".", *, summary: bool = False) -> None:
        self.output_dir = Path(output_dir)
        self.summary = summary
        self._parts: list[OOFResult] = []
        self._scores: dict[int, float] = {}
        self._losses: dict[int, float] = {}

    def __call__(
        self,
        fold: int,
        logits: Tensor,
        targets: Tensor | None = None,
        ids: Sequence[str | int] | None = None,
        *,
        score: float | Tensor | None = None,
        loss: float | Tensor | None = None,
    ) -> OOFResult:
        """Save all collected predictions and fold statistics after one complete fold.

        Args:
            fold: Nonnegative fold number. Calling again replaces that fold in full.
            logits: Held-out predictions of shape (N,) or (N, C), saved as supplied.
            targets: Optional targets of shape (N,) or (N, C) in prediction order.
            ids: Optional sequence of N sample identifiers in prediction order.
            score: Optional finite scalar score for this fold.
            loss: Optional finite scalar loss for this fold.

        Returns:
            Cumulative OOFResult after writing oof.csv and oof_summary.csv.
            The summary flag controls console output only.
        """
        _validate_fold(fold)
        # Stage a new collection without copying tensors from the other folds.
        pending = OOF(self.output_dir)
        pending._parts = [part for part in self._parts if part.folds[0].item() != fold]
        pending._scores = self._scores.copy()
        pending._losses = self._losses.copy()
        pending._scores.pop(fold, None)
        pending._losses.pop(fold, None)
        pending.update(fold, logits, targets, ids, score=score, loss=loss)
        result = pending.compute()
        report = _summary(result.folds, pending._scores, pending._losses)
        pending._save_files(report)
        self._parts = pending._parts
        self._scores = pending._scores
        self._losses = pending._losses
        if self.summary:
            _show(report)
        return result

    def _save_files(self, report: _Report) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        predictions = self.output_dir / "oof.csv"
        summary = self.output_dir / "oof_summary.csv"
        with TemporaryDirectory(dir=self.output_dir, prefix=".oof-") as tmp:
            staged = Path(tmp)
            samples = self.save(staged / predictions.name)
            stats = staged / summary.name
            with stats.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([name.lower() for name in report.headers])
                writer.writerows(report.rows)
                writer.writerows(report.stats)
                writer.writerow(["Total", report.total, *([""] * (len(report.headers) - 2))])

            backup = staged / "previous.csv"
            if summary.is_file():
                copyfile(summary, backup)
            stats.replace(summary)
            try:
                samples.replace(predictions)
            except OSError:
                if backup.exists():
                    backup.replace(summary)
                else:
                    summary.unlink()
                raise

    def update(
        self,
        fold: int,
        preds: Tensor,
        targets: Tensor | None = None,
        ids: Sequence[str | int] | None = None,
        *,
        score: float | Tensor | None = None,
        loss: float | Tensor | None = None,
    ) -> None:
        """Append a validation fold or batch. Keep targets and IDs consistent across calls.

        Args:
            fold: Nonnegative fold number. Multiple batches may share a fold number.
            preds: Tensor of shape (N, ...) with one prediction per held-out sample.
            targets: Optional tensor of shape (N, ...) in prediction order.
            ids: Optional sequence of N sample identifiers in prediction order.
            score: Optional finite scalar score for the entire validation fold. Supply
                once per fold, even when adding predictions in batches.
            loss: Optional finite scalar loss for the entire validation fold. Conflicting
                scores or losses for the same fold raise ValueError.

        Returns:
            None. Stores detached CPU copies, preserving input order and tensor dtypes.
        """
        _validate_fold(fold)
        if not isinstance(preds, Tensor) or preds.ndim == 0 or not preds.numel():
            raise ValueError("preds must be a nonempty tensor with a sample dimension")
        n = len(preds)
        if targets is not None and (
            not isinstance(targets, Tensor)
            or targets.ndim == 0
            or len(targets) != n
            or not targets.numel()
        ):
            raise ValueError("targets must have one row per prediction")
        if ids is not None and (isinstance(ids, (str, bytes)) or len(ids) != n):
            raise ValueError("ids must contain one identifier per prediction")
        if self._parts:
            first = self._parts[0]
            if (first.ids is None) != (ids is None) or (first.targets is None) != (targets is None):
                raise ValueError("provide targets and ids consistently across updates")
            for name, old, new in (
                ("preds", first.preds, preds),
                ("targets", first.targets, targets),
            ):
                if (
                    old is not None
                    and new is not None
                    and (old.shape[1:] != new.shape[1:] or old.dtype != new.dtype)
                ):
                    raise ValueError(f"{name} must keep the same trailing shape and dtype")
        fold_score = _fold_value("score", score, fold, self._scores)
        fold_loss = _fold_value("loss", loss, fold, self._losses)
        self._parts.append(
            OOFResult(
                preds.detach().to("cpu", copy=True),
                torch.full((n,), fold, dtype=torch.long, device="cpu"),
                targets.detach().to("cpu", copy=True) if targets is not None else None,
                list(ids) if ids is not None else None,
            )
        )
        if fold_score is not None:
            self._scores[fold] = fold_score
        if fold_loss is not None:
            self._losses[fold] = fold_loss

    def compute(self) -> OOFResult:
        """Combine the collected batches without clearing them.

        Returns:
            An OOFResult in update order with CPU tensors preds and folds, optional targets
            and an optional list of ids. Missing fields are None. Empty collections raise ValueError.
        """
        if not self._parts:
            raise ValueError("call update() before compute()")
        preds = torch.cat([p.preds for p in self._parts])
        folds = torch.cat([p.folds for p in self._parts])
        targets = [p.targets for p in self._parts if p.targets is not None]
        ids = [i for p in self._parts if p.ids is not None for i in p.ids]
        if self.summary:
            _show(_summary(folds, self._scores, self._losses))
        return OOFResult(preds, folds, torch.cat(targets) if targets else None, ids or None)

    def save(self, path: str | Path) -> Path:
        """Write one CSV row per sample, keeping the order of update calls.

        Args:
            path: Destination CSV file. Existing contents are replaced.

        Returns:
            The output path. Columns are id (optional), fold, target (optional) and pred.
            Multi-column tensors use numbered columns. For spatial tensors use compute() instead.
        """
        if not self._parts:
            raise ValueError("call update() before save()")
        first = self._parts[0]
        columns = ["id", "fold"] if first.ids is not None else ["fold"]
        for name, tensor in (("target", first.targets), ("pred", first.preds)):
            if tensor is None:
                continue
            if tensor.ndim > 2:
                raise ValueError("CSV supports (N,) and (N, C) tensors only")
            width = 1 if tensor.ndim == 1 else tensor.size(1)
            columns.extend([name] if width == 1 else [f"{name}_{i}" for i in range(width)])
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            for part in self._parts:
                for i, fold in enumerate(part.folds.tolist()):
                    row = [part.ids[i], fold] if part.ids is not None else [fold]
                    if part.targets is not None:
                        row.extend(part.targets[i].reshape(-1).tolist())
                    row.extend(part.preds[i].reshape(-1).tolist())
                    writer.writerow(row)
        return output

    def reset(self) -> None:
        """Clear all updates for reuse in a new run.

        Returns:
            None. Keeps the summary setting and leaves previous results untouched.
        """
        self._parts.clear()
        self._scores.clear()
        self._losses.clear()


def _validate_fold(fold: int) -> None:
    if isinstance(fold, bool) or not isinstance(fold, int) or fold < 0:
        raise ValueError("fold must be a nonnegative integer")


def _fold_value(
    name: str, value: float | Tensor | None, fold: int, previous: dict[int, float]
) -> float | None:
    if value is None:
        return None
    if isinstance(value, Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be a finite scalar")
        value = value.item()
    if isinstance(value, (bool, str, bytes, complex)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar")
    if fold in previous and previous[fold] != value:
        raise ValueError(f"conflicting {name} for fold {fold}")
    return float(value)


class _Report(NamedTuple):
    headers: list[str]
    rows: list[list[str | float | None]]
    stats: list[list[str | float | None]]
    total: int


def _summary(folds: Tensor, scores: dict[int, float], losses: dict[int, float]) -> _Report:
    labels, counts = torch.unique(folds, sorted=True, return_counts=True)
    metrics = {key: data for key, data in (("Score", scores), ("Loss", losses)) if data}
    headers = ["Fold", "Validation", *metrics]
    rows: list[list[str | float | None]] = []
    for fold, count in zip(labels.tolist(), counts.tolist(), strict=True):
        rows.append([str(fold), str(count), *(data.get(fold) for data in metrics.values())])
    stats: list[list[str | float | None]] = []
    if metrics:
        stats = [
            ["Mean", "", *(mean(data.values()) for data in metrics.values())],
            ["Std", "", *(pstdev(data.values()) for data in metrics.values())],
        ]
    return _Report(headers, rows, stats, len(folds))


def _show(report: _Report) -> None:
    def display(row: list[str | float | None]) -> list[str]:
        return [v if isinstance(v, str) else "-" if v is None else f"{v:.4f}" for v in row]

    try:
        from rich import get_console
        from rich.table import Table
    except ImportError:
        print("📊 OOF | " + " | ".join(report.headers))
        for row in report.rows + report.stats:
            print("    | " + " | ".join(display(row)))
        print(f"Total validation samples: {report.total}")
        return
    table = Table(title="📊 OOF", header_style="bold bright_cyan")
    for header in report.headers:
        table.add_column(header, justify="left" if header == "Fold" else "right")
    for row in report.rows:
        table.add_row(*display(row))
    table.add_section()
    for row in report.stats:
        table.add_row(*display(row), style="bold cyan")
    table.add_row("Total", str(report.total), style="bold bright_yellow")
    get_console().print(table)
