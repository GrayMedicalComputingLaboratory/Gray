"""Classification metrics selected through TorchMetrics."""
from __future__ import annotations

from typing import Any

import torch
from torchmetrics.classification import (
    Accuracy,
    AveragePrecision,
    F1Score,
    Precision,
    Recall,
    AUROC,
)


_METRICS = {
    "accuracy": Accuracy,
    "precision": Precision,
    "recall": Recall,
    "f1": F1Score,
    "f1_score": F1Score,
    "roc_auc": AUROC,
    "auc": AUROC,
    "average_precision": AveragePrecision,
    "ap": AveragePrecision,
}


def build_metrics(config: dict[str, Any]):
    """Build selected TorchMetrics classification metrics, ignoring case."""
    selected = config.get("metric", ["accuracy"])
    selected = [selected] if isinstance(selected, str) else list(selected)
    names = [str(name).strip().lower() for name in selected]
    unknown = sorted(set(names) - _METRICS.keys())
    if unknown:
        raise ValueError(f"unsupported classification metrics: {unknown}")
    names = list(dict.fromkeys(names))

    def metric_fn(outputs, targets) -> dict[str, float]:
        """Calculate each selected classification metric for one batch."""
        classes = outputs.shape[1]
        task = "binary" if classes <= 2 else "multiclass"
        labels = targets.reshape(-1).long()
        if classes == 1:
            scores = outputs.reshape(-1).sigmoid()
        elif classes == 2:
            scores = outputs.softmax(dim=1)[:, 1]
        else:
            scores = outputs
        result = {}
        for name in names:
            kwargs = {"task": task}
            if task == "multiclass":
                kwargs.update(num_classes=classes, average="weighted")
            metric = _METRICS[name](**kwargs).to(outputs.device)
            result[name.removesuffix("_score")] = float(metric(scores, labels).item())
        return result

    return metric_fn
