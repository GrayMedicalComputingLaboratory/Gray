"""Utilities for validating and saving out-of-fold predictions."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


def validate_oof_scores(
    targets: Any,
    predictions: Any,
    scorer: Callable[[Any, Any], float],
) -> float:
    """Validate aligned OOF arrays and return a project-selected score.

    Args:
        targets: Ground-truth values in dataset order.
        predictions: OOF predictions with the same first dimension as targets.
        scorer: Callable that accepts ``(targets, predictions)`` and returns a score.

    Raises:
        ValueError: If arrays are empty, misaligned, or predictions are non-finite.
        TypeError: If the scorer does not return a finite numeric value.
    """
    target_array = np.asarray(targets)
    prediction_array = np.asarray(predictions)
    if target_array.ndim == 0 or prediction_array.ndim == 0:
        raise ValueError("OOF targets and predictions must have a sample dimension")
    if target_array.shape[0] == 0 or target_array.shape[0] != prediction_array.shape[0]:
        raise ValueError("OOF targets and predictions must have the same non-zero sample count")
    if not np.issubdtype(prediction_array.dtype, np.number):
        raise TypeError("OOF predictions must be numeric")
    if not np.isfinite(prediction_array).all():
        raise ValueError("OOF predictions contain non-finite values")
    score = scorer(target_array, prediction_array)
    if isinstance(score, bool) or not isinstance(score, (int, float, np.number)):
        raise TypeError("OOF scorer must return a finite numeric value")
    score = float(score)
    if not np.isfinite(score):
        raise ValueError("OOF score must be finite")
    return score


def save_oof_scores(scores: Any, path: str | Path) -> Path:
    """Validate and save OOF predictions as a NumPy ``.npy`` file.

    Args:
        scores: Numeric OOF predictions; the first dimension is the sample axis.
        path: Destination path. The ``.npy`` suffix is added when absent.

    Returns:
        Absolute path of the saved array.

    Raises:
        ValueError: If scores are empty or contain non-finite values.
        TypeError: If scores are not numeric.
    """
    array = np.asarray(scores)
    if array.ndim == 0 or array.shape[0] == 0:
        raise ValueError("OOF scores must contain at least one sample")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("OOF scores must be numeric")
    if not np.isfinite(array).all():
        raise ValueError("OOF scores contain non-finite values")
    destination = Path(path).expanduser().resolve()
    if destination.suffix != ".npy":
        destination = destination.with_suffix(".npy")
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, array)
    return destination



def generate_oof_visualizations(y_true: Any, probabilities: Any, records: Any,
                                config: dict[str, Any], output_dir: str | Path,
                                *, fold_metrics: Any = None) -> dict[str, Any]:
    """Generate OOF plots and optional interactive HTML gallery."""
    options = config.get("oof", {})
    output = Path(output_dir)
    result: dict[str, Any] = {"plots": [], "gallery": None}
    if options.get("plot", False):
        from utils.plot import plot_classification_report
        result["plots"] = plot_classification_report(
            y_true, probabilities, output / "plots",
            class_names=options.get("class_names"), fold_metrics=fold_metrics,
        )
    if options.get("html", False):
        from utils.plot import ErrorCaseGallery
        gallery = ErrorCaseGallery(
            high_confidence=float(options.get("high_confidence", 0.9)),
            low_confidence=float(options.get("low_confidence", 0.5)),
        )
        result["gallery"] = gallery.generate(records, output / "gallery")
    return result


def run_oof(config: dict[str, Any], folds: list[dict[str, Any]], device: Any) -> dict[str, str]:
    """Run held-out inference for each trained fold and save numeric OOF arrays.

    Classification outputs are converted to probabilities, segmentation outputs
    are stored as model outputs, and detection rows use [sample_index, class_id,
    score, x1, y1, x2, y2]. Detection targets are project-specific and omitted.
    """
    import torch

    from data.data_utils import build_loader
    from model.model import build_model, forward_model
    from utils.utils import load_checkpoint, move_to_device

    task = str(config.get("task", "classification")).lower()
    if task not in {"classification", "segmentation", "detection"}:
        raise ValueError(f"unsupported OOF task: {task}")
    predictions, targets_all, fold_ids = [], [], []
    sample_offset = 0
    for result in sorted(folds, key=lambda item: int(item["fold"])):
        fold = int(result["fold"])
        fold_config = dict(config)
        fold_config["_fold"] = fold
        model = build_model(fold_config).to(device)
        load_checkpoint(Path(result["checkpoint"]), model, fold_config, device)
        model.eval()
        fold_predictions, fold_targets = [], []
        with torch.inference_mode():
            for batch in build_loader(fold_config, "valid"):
                images = move_to_device(batch["image"], device)
                target = move_to_device(batch.get("target"), device)
                output = forward_model(model, images, target)
                if task == "detection":
                    if not isinstance(output, (list, tuple)):
                        raise TypeError("detection OOF expects prediction dictionaries")
                    for offset, item in enumerate(output):
                        boxes = item["boxes"].detach().cpu().numpy().reshape(-1, 4)
                        scores = item["scores"].detach().cpu().numpy().reshape(-1, 1)
                        labels = item["labels"].detach().cpu().numpy().reshape(-1, 1)
                        indices = np.full((len(boxes), 1), sample_offset + offset)
                        fold_predictions.append(np.concatenate((indices, labels, scores, boxes), axis=1))
                    sample_offset += len(output)
                    continue
                if not torch.is_tensor(output) or not torch.is_tensor(target):
                    raise TypeError(f"{task} OOF requires tensor outputs and targets")
                if task == "classification":
                    output = output.sigmoid() if output.shape[-1] == 1 else output.softmax(dim=1)
                fold_predictions.append(output.detach().cpu().numpy())
                fold_targets.append(target.detach().cpu().numpy())
        if not fold_predictions:
            raise RuntimeError(f"fold {fold} produced no OOF predictions")
        array = np.concatenate(fold_predictions, axis=0)
        predictions.append(array)
        if task != "detection":
            target_array = np.concatenate(fold_targets, axis=0)
            if len(array) != len(target_array):
                raise ValueError(f"fold {fold} targets and predictions are misaligned")
            targets_all.append(target_array)
            fold_ids.append(np.full(len(array), fold, dtype=np.int16))
            sample_offset += len(array)
        else:
            fold_ids.extend([fold] * len(array))
    output_dir = Path(config["_run_dir"]) / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"predictions": str(save_oof_scores(np.concatenate(predictions), output_dir / "oof.npy"))}
    if task != "detection":
        paths["targets"] = str(save_oof_scores(np.concatenate(targets_all), output_dir / "oof_targets.npy"))
    paths["folds"] = str(save_oof_scores(np.asarray(fold_ids, dtype=np.int16), output_dir / "oof_folds.npy"))
    return paths
