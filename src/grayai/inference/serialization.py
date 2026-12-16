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
    """Build a prediction record with unique IDs, a tensor, score space, class order and provenance.

    Args:
        ids: Unique sample IDs in prediction order. Supply at least one.
        values: Prediction tensor with one row per sample. Axis 1 holds classes when classes is
            supplied.
        space: Meaning of the stored scores, one of logits, probabilities or values.
        classes: Unique names in prediction column order. Leave empty when there is no class
            axis.
        provenance: Text identifying the prediction source, such as a model name or checkpoint
            version.

    Returns:
        A dictionary with ids, values (one row per ID), space, classes and provenance.
    """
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
    """Validate and save a prediction record in a versioned checkpoint.

    Args:
        path: Destination file for the prediction record.
        record: Record built by predictions, validated again before saving.

    Returns:
        None. Writes the validated record to the checkpoint under state['predictions'].
    """
    save_checkpoint(path, {"predictions": predictions(**record)})


def load_predictions(path: Path | str) -> dict[str, Any]:
    """Load saved prediction records and revalidate IDs, classes and score space.

    Args:
        path: Prediction file created by save_predictions.

    Returns:
        A dictionary with ids, values (one row per ID), space, classes and provenance.
    """
    return predictions(**load_checkpoint(path)["state"]["predictions"])
