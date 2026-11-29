"""Python logging plus optional Weights & Biases and SwanLab backends."""

from __future__ import annotations

import logging
from typing import Any

_LOGGER = logging.getLogger(__name__)


def setup_logging() -> logging.Logger:
    """Configure standard logging for command-line training."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    return _LOGGER


class ExperimentLogger:
    def __init__(self, config: dict[str, Any]):
        """Initialize configured experiment tracking backends."""
        self.backends = []
        logging_config = config.get("logging", {})
        if logging_config.get("wandb", {}).get("enabled", False):
            import wandb

            self.backends.append(
                wandb.init(
                    project=logging_config["wandb"].get("project"),
                    name=logging_config["wandb"].get("name"),
                    config=config,
                )
            )
        if logging_config.get("swanlab", {}).get("enabled", False):
            import swanlab

            self.backends.append(
                swanlab.init(
                    project=logging_config["swanlab"].get("project"),
                    experiment_name=logging_config["swanlab"].get("name"),
                    config=config,
                )
            )

    def log(self, values: dict[str, Any], step: int | None = None) -> None:
        """Log metrics through every configured backend."""
        _LOGGER.info("metrics step=%s %s", step, values)
        for backend in self.backends:
            backend.log(values, step=step) if step is not None else backend.log(values)

    def finish(self) -> None:
        """Close configured experiment tracking runs."""
        for backend in self.backends:
            finish = getattr(backend, "finish", None)
            if callable(finish):
                finish()
