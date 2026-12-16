"""GrayAI inference serialization utilities."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from torch import Tensor

from grayai.io import load_checkpoint, save_checkpoint


def predictions(
    ids: Sequence[str],
    values: Tensor,
    *,
    space: str,
    classes: Sequence[str] = (),
    provenance: str = "",
) -> dict[str, Any]:
    if len(set(ids)) != len(ids) or len(ids) != len(values) or not ids:
        raise ValueError("invalid IDs")
    if classes and (
        values.ndim < 2 or values.shape[1] != len(classes) or len(set(classes)) != len(classes)
    ):
        raise ValueError("class mismatch")
    if space not in {"logits", "probabilities", "values"}:
        raise ValueError("invalid score space")
    return {
        "ids": list(ids),
        "values": values,
        "space": space,
        "classes": list(classes),
        "provenance": provenance,
    }


def save_predictions(path: Path | str, record: dict[str, Any]) -> None:
    save_checkpoint(path, {"predictions": predictions(**record)})


def load_predictions(path: Path | str) -> dict[str, Any]:
    return predictions(**load_checkpoint(path)["state"]["predictions"])
