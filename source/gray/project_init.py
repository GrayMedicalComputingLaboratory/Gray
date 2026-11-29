"""Project scaffolding for new Gray computer-vision projects."""

from __future__ import annotations

import re
from pathlib import Path


class ProjectExistsError(FileExistsError):
    """Raised when project generation would overwrite an existing directory."""


def normalize_package_name(name: str) -> str:
    """Convert a project name into a valid Python package name."""
    value = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_").lower()
    if not value:
        raise ValueError("project name must contain at least one letter or number")
    if value[0].isdigit():
        value = f"project_{value}"
    return value


def _render(text: str, replacements: dict[str, str]) -> str:
    """Render project and task placeholders in one template file."""
    for key, value in replacements.items():
        text = text.replace(f"{{{{{key}}}}}", value)
    return text


def _task_sources(task: str) -> dict[str, str]:
    """Return task-specific model, loss and metric source files."""
    common = {
        "classification": {
            "model/model.py": '''"""Classification model entrypoints."""
from __future__ import annotations

from typing import Any


def build_model(config: dict[str, Any]):
    """Build and return the classification model."""
    pass


def forward_model(model, images, targets):
    """Run one classification forward pass."""
    return model(images)
''',
            "loss/loss.py": '''"""Classification loss entrypoint."""
from __future__ import annotations

from typing import Any

import torch


def build_loss(config: dict[str, Any]):
    """Build the configured classification loss."""
    """Build the configured classification loss."""
    name = str(config.get("loss", {}).get("name", "cross_entropy")).lower()
    if name in {"cross_entropy", "ce"}:
        return torch.nn.CrossEntropyLoss()
    if name in {"bce", "bce_with_logits"}:
        return torch.nn.BCEWithLogitsLoss()
    raise ValueError(f"unsupported classification loss: {name}")
''',
            "metric/metric.py": '''"""Classification metrics selected through TorchMetrics."""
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
''',
        },
        "segmentation": {
            "model/model.py": '''"""Segmentation model entrypoints."""
from __future__ import annotations

from typing import Any


def build_model(config: dict[str, Any]):
    """Build and return the segmentation model."""
    pass


def forward_model(model, images, targets):
    """Run one segmentation forward pass."""
    return model(images)
''',
            "loss/loss.py": '''"""Segmentation loss entrypoint."""
from __future__ import annotations

from typing import Any

from monai.losses import DiceLoss


def build_loss(config: dict[str, Any]):
    """Build the configured segmentation loss."""
    return DiceLoss(sigmoid=True)
''',
            "metric/metric.py": '''"""Segmentation metrics selected through TorchMetrics."""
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
''',
        },
        "detection": {
            "model/model.py": '''"""Detection model entrypoints."""
from __future__ import annotations

from typing import Any


def build_model(config: dict[str, Any]):
    """Build and return the detection model."""
    pass


def forward_model(model, images, targets):
    """Run one detection forward pass with target annotations."""
    return model(images, targets)
''',
            "loss/loss.py": '''"""Detection loss entrypoint."""
from __future__ import annotations

from typing import Any


def build_loss(config: dict[str, Any]):
    """Build the detection loss from the model loss dictionary."""
    def loss_fn(outputs, targets):
        """Sum the losses returned by a detection model."""
        if not isinstance(outputs, dict):
            raise TypeError("detection training expects a loss dictionary")
        return sum(outputs.values())

    return loss_fn
''',
            "metric/metric.py": '''"""Detection metrics selected through TorchMetrics."""
from __future__ import annotations

from typing import Any

from torchmetrics.detection import MeanAveragePrecision


_METRICS = {"map": "map", "map_50": "map_50", "map_75": "map_75", "mar_100": "mar_100"}


def build_metrics(config: dict[str, Any]):
    """Build selected TorchMetrics detection metrics, ignoring case."""
    selected = config.get("metric", ["map"])
    selected = [selected] if isinstance(selected, str) else list(selected)
    names = [str(name).strip().lower() for name in selected]
    unknown = sorted(set(names) - _METRICS.keys())
    if unknown:
        raise ValueError(f"unsupported detection metrics: {unknown}")
    names = list(dict.fromkeys(names))
    metric = MeanAveragePrecision()

    def metric_fn(outputs, targets) -> dict[str, float]:
        """Calculate the selected detection metric values for one batch."""
        metric.update(outputs, targets)
        values = metric.compute()
        metric.reset()
        return {name: float(values[name].item()) for name in names}

    return metric_fn
''',
        },
    }
    return common[task]


def create_project(path: str | Path, *, task: str = "classification") -> Path:
    """Generate a starter Gray project and return its absolute path."""
    target = Path(path).expanduser().resolve()
    if target.exists():
        raise ProjectExistsError(f"refusing to overwrite existing path: {target}")
    if task not in {"classification", "segmentation", "detection"}:
        raise ValueError("task must be one of: classification, segmentation, detection")

    project_name = target.name
    replacements = {
        "PROJECT_NAME": project_name,
        "PACKAGE_NAME": normalize_package_name(project_name),
        "TASK": task,
        "DEFAULT_METRIC": {"classification": "Accuracy", "segmentation": "Dice", "detection": "mAP"}[task],
    }
    templates = Path(__file__).parent / "templates" / "source_project"
    for source in templates.rglob("*"):
        if "__pycache__" in source.parts or source.suffix in {".pyc", ".pyo"}:
            continue
        if not source.is_file():
            continue
        relative = source.relative_to(templates)
        destination = target / str(relative).replace(
            "__PACKAGE__", replacements["PACKAGE_NAME"]
        )
        if relative.name == "project.gitignore":
            destination = target / ".gitignore"
        destination.parent.mkdir(parents=True, exist_ok=True)
        content = _render(source.read_text(encoding="utf-8"), replacements)
        destination.write_text(content, encoding="utf-8")

    for relative, content in _task_sources(task).items():
        (target / "source" / relative).write_text(content, encoding="utf-8")
    return target


__all__ = ["ProjectExistsError", "create_project", "normalize_package_name"]
