"""Export project weights into an independent TorchScript model."""

from __future__ import annotations

import argparse
import logging

import torch
from model.model import build_model
from utils.utils import (
    checkpoint_path,
    load_checkpoint,
    load_config,
    output_dir,
    write_json,
)


def export_model(config: dict) -> dict:
    """Export the project model without runtime project dependencies."""
    device = torch.device("cpu")
    model = build_model(config).to(device)
    load_checkpoint(checkpoint_path(config), model, config, device)
    model.eval()
    output = output_dir(config, "server_model")
    output.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model).save(str(output / "model.pt"))
    manifest = {
        "format": "gray.server.v1",
        "backend": "torchscript",
        "task": config.get("task", "classification"),
    }
    write_json(output / "manifest.json", manifest)
    return {
        "model": str(output / "model.pt"),
        "manifest": str(output / "manifest.json"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = load_config(args.config)
    config["_fold"] = args.fold
    logging.getLogger(__name__).info("result=%s", export_model(config))
