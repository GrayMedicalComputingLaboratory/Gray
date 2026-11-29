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
            "metric/metric.py": '''"""Classification metric entrypoint."""
from __future__ import annotations

from typing import Any

from sklearn.metrics import accuracy_score


def build_metrics(config: dict[str, Any]):
    """Build the classification accuracy metric."""
    def metric_fn(outputs, targets) -> dict[str, float]:
        """Calculate the configured task metric for one batch."""
        """Calculate classification accuracy for one batch."""
        predictions = outputs.argmax(dim=1).detach().cpu().numpy()
        labels = targets.detach().cpu().numpy()
        return {"accuracy": float(accuracy_score(labels, predictions))}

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
            "metric/metric.py": '''"""Segmentation metric entrypoint."""
from __future__ import annotations

from typing import Any

import torch
from monai.metrics import DiceMetric


def build_metrics(config: dict[str, Any]):
    """Build the MONAI Dice metric."""
    metric = DiceMetric(include_background=True, reduction="mean")

    def metric_fn(outputs, targets) -> dict[str, float]:
        """Calculate Dice for one segmentation batch."""
        predictions = (torch.sigmoid(outputs) > 0.5).float()
        score = metric(predictions, targets.float())
        return {"dice": float(score.mean().item())}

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
            "metric/metric.py": '''"""Detection metric entrypoint."""
from __future__ import annotations

from typing import Any

from torchmetrics.detection import MeanAveragePrecision


def build_metrics(config: dict[str, Any]):
    """Build the TorchMetrics mean average precision metric."""
    metric = MeanAveragePrecision()

    def metric_fn(outputs, targets) -> dict[str, float]:
        """Calculate detection mAP for one batch."""
        metric.update(outputs, targets)
        result = metric.compute()
        metric.reset()
        return {"map": float(result["map"].item())}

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
