"""Collect held-out predictions independently of the training loop."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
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
        summary: Print validation counts per fold and the total on compute(). Default False.
    """

    def __init__(self, *, summary: bool = False) -> None:
        self.summary = summary
        self._parts: list[OOFResult] = []

    def update(
        self,
        fold: int,
        preds: Tensor,
        targets: Tensor | None = None,
        ids: Sequence[str | int] | None = None,
    ) -> None:
        """Append a validation fold or batch. Use the same optional fields on every call.

        Args:
            fold: Nonnegative fold number. Multiple batches may share a fold number.
            preds: Tensor of shape (N, ...) with one prediction per held-out sample.
            targets: Optional tensor of shape (N, ...) in prediction order.
            ids: Optional sequence of N sample identifiers in prediction order.

        Returns:
            None. Stores detached CPU copies, preserving input order and tensor dtypes.
        """
        if isinstance(fold, bool) or not isinstance(fold, int) or fold < 0:
            raise ValueError("fold must be a nonnegative integer")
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
        self._parts.append(
            OOFResult(
                preds.detach().to("cpu", copy=True),
                torch.full((n,), fold, dtype=torch.long, device="cpu"),
                targets.detach().to("cpu", copy=True) if targets is not None else None,
                list(ids) if ids is not None else None,
            )
        )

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
            _show(folds)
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


def _show(folds: Tensor) -> None:
    labels, counts = torch.unique(folds, sorted=True, return_counts=True)
    rows = list(zip(labels.tolist(), counts.tolist(), strict=True))
    try:
        from rich import get_console
        from rich.table import Table
    except ImportError:
        print("OOF | Fold | Validation")
        for label, count in rows:
            print(f"    | {label} | {count}")
        print(f"Total validation samples: {len(folds)}")
        return
    table = Table(title="OOF", header_style="bold bright_cyan")
    table.add_column("Fold")
    table.add_column("Validation", justify="right")
    for label, count in rows:
        table.add_row(str(label), str(count))
    table.add_section()
    table.add_row("Total", str(len(folds)), style="bold bright_yellow")
    get_console().print(table)
