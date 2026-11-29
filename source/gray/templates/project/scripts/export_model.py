"""Export the trained project model into an independent server package."""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

import torch

from gray import load_config
from gray.core.config import resolve_path
from gray.experiment import artifact_dir
from gray.utils.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    checkpoint = artifact_dir(config, "train") / config["train"]["checkpoint_name"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}. Run gray train first.")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["config"]["model"] != config["model"]:
        raise ValueError("model configuration differs from the training checkpoint")
    create_model = import_module("{{PACKAGE_NAME}}.model").create_model
    model = create_model(config).eval()
    model.load_state_dict(payload["model"])
    model_path = resolve_path(config, config["train"]["server_model_dir"])
    model_path.mkdir(parents=True, exist_ok=True)
    scripted = torch.jit.script(model)
    scripted.save(str(model_path / "model.ts"))
    manifest = {
        "format": "gray.server.v1",
        "backend": "torchscript",
        "input": {"type": "image", "size": int(config["model"]["image_size"]), "channels": 3},
        "output": {"type": "classification", "num_classes": int(config["model"]["num_classes"])},
    }
    write_json(model_path / "manifest.json", manifest)
    print(f"exported independent server model to {model_path}")


if __name__ == "__main__":
    main()
