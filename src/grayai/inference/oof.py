"""Out-of-fold predictions for a fixed cross-validation split."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor


def _split(folds: Tensor | Sequence[int]) -> tuple[Tensor, Tensor, Tensor]:
    ids = torch.as_tensor(folds, device="cpu")
    if ids.ndim != 1 or ids.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("folds must be a one-dimensional sequence of integer fold IDs")
    labels, counts = torch.unique(ids, sorted=True, return_counts=True)
    if len(labels) < 2 or labels[0] < 0:
        raise ValueError("expected at least two distinct nonnegative fold IDs")
    return ids, labels, counts


def _show(labels: Tensor, counts: Tensor) -> None:
    total = int(counts.sum())
    rows = [
        (str(label), str(total - n), str(n))
        for label, n in zip(labels.tolist(), counts.tolist(), strict=True)
    ]
    try:
        from rich import get_console
        from rich.table import Table
    except ImportError:
        print("OOF | Fold | Train | Validation")
        for label, train, valid in rows:
            print(f"    | {label} | {train} | {valid}")
        print(f"Total validation samples: {total}")
        return
    table = Table(title="OOF", header_style="bold bright_cyan")
    table.add_column("Fold")
    table.add_column("Train", justify="right")
    table.add_column("Validation", justify="right")
    for row in rows:
        table.add_row(*row)
    table.add_section()
    table.add_row("Total", "—", str(total), style="bold bright_yellow")
    get_console().print(table)


def oof_summary(folds: Tensor | Sequence[int]) -> None:
    """Display the sizes of the training and validation sets without running a model.

    Args:
        folds: One nonnegative integer fold ID per sample, with at least two distinct IDs.

    Returns:
        None. Prints counts per fold and the total validation sample count. Uses a Rich
        table when available and plain text otherwise.
    """
    _, labels, counts = _split(folds)
    _show(labels, counts)


def oof(
    folds: Tensor | Sequence[int],
    fit_predict: Callable[[Tensor, Tensor], Tensor],
    *,
    summary: bool = False,
) -> Tensor:
    """Run one held-out prediction per sample and restore the original sample order.

    Args:
        folds: One nonnegative integer fold ID per sample, with at least two distinct IDs.
            Folds run in ascending ID order. Keep related samples in the same fold.
        fit_predict: Called with CPU int64 training and validation indices. Fit a fresh
            model and preprocessing on training rows only. Return predictions in validation
            index order, shaped (n_valid, ...), with consistent shape, dtype and device.
        summary: Print the same fold counts as oof_summary before fitting. Defaults to False.

    Returns:
        A detached tensor of shape (n_samples, ...) in input order, with the dtype and
        device of the predictions. The summary flag does not change this result.
    """
    ids, labels, counts = _split(folds)
    if summary:
        _show(labels, counts)
    result = None
    for label in labels:
        held_out = ids == label
        train = torch.where(~held_out)[0]
        valid = torch.where(held_out)[0]
        pred = fit_predict(train, valid.clone())
        if not isinstance(pred, Tensor) or pred.ndim == 0 or len(pred) != len(valid):
            raise ValueError(f"fold {label.item()}: expected one tensor row per validation sample")
        if result is None:
            result = pred.new_empty((len(ids), *pred.shape[1:]))
        elif (
            pred.shape[1:] != result.shape[1:]
            or pred.dtype != result.dtype
            or pred.device != result.device
        ):
            raise ValueError(f"fold {label.item()}: inconsistent prediction shape, dtype or device")
        result.index_copy_(0, valid.to(pred.device), pred.detach())
    assert result is not None
    return result
