"""Example project-owned workflow stage for the Gray CLI."""

from __future__ import annotations

from typing import Any

from gray.experiment import artifact_dir
from gray.utils.io import write_json


def train(config: dict[str, Any]) -> dict[str, Any]:
    """Write a small workflow summary without prescribing a training loop."""
    output = artifact_dir(config, "train", create=True)
    summary = {
        "experiment_id": config["experiment_id"],
        "status": "complete",
        "message": "Replace this example with the project's training pipeline.",
    }
    write_json(output / "summary.json", summary)
    return summary