"""Project-aware local inference entrypoint."""

from __future__ import annotations

import argparse
import logging

from model.model import build_model
from utils.utils import checkpoint_path, load_checkpoint, load_config, resolve_device


def main() -> None:
    """Load the project model and run project-specific local inference."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    config["_fold"] = args.fold
    device = resolve_device(config["training"].get("device", "cpu"))
    model = build_model(config).to(device)
    load_checkpoint(checkpoint_path(config), model, config, device).eval()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger(__name__).info(
        "model loaded for local inference: %s",
        checkpoint_path(config),
    )
    logging.getLogger(__name__).info(
        "implement project-specific local inference after model loading"
    )


if __name__ == "__main__":
    main()
