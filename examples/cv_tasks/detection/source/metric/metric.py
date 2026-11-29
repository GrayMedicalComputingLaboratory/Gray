"""Detection metrics selected through TorchMetrics."""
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
