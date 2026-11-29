"""Segmentation metrics selected through TorchMetrics."""
from __future__ import annotations

from typing import Any

import torch
from torchmetrics.classification import F1Score, JaccardIndex, Precision, Recall


_METRICS = {
    "dice": F1Score,
    "f1": F1Score,
    "iou": JaccardIndex,
    "jaccard": JaccardIndex,
    "precision": Precision,
    "recall": Recall,
}


def build_metrics(config: dict[str, Any]):
    """Build selected TorchMetrics segmentation metrics, ignoring case."""
    selected = config.get("metric", ["dice"])
    selected = [selected] if isinstance(selected, str) else list(selected)
    names = [str(name).strip().lower() for name in selected]
    unknown = sorted(set(names) - _METRICS.keys())
    if unknown:
        raise ValueError(f"unsupported segmentation metrics: {unknown}")
    names = list(dict.fromkeys(names))

    def metric_fn(outputs, targets) -> dict[str, float]:
        """Calculate each selected segmentation metric for one batch."""
        classes = outputs.shape[1]
        task = "binary" if classes == 1 else "multiclass"
        if classes == 1:
            scores = outputs.squeeze(1).sigmoid()
            labels = targets.squeeze(1) if targets.ndim == outputs.ndim else targets
            labels = labels.long()
        else:
            scores = outputs
            labels = targets.argmax(1) if targets.ndim == outputs.ndim else targets
            labels = labels.long()
        result = {}
        for name in names:
            kwargs = {"task": task}
            if task == "multiclass":
                kwargs.update(num_classes=classes, average="macro")
            metric = _METRICS[name](**kwargs).to(outputs.device)
            result[name] = float(metric(scores, labels).item())
        return result

    return metric_fn
