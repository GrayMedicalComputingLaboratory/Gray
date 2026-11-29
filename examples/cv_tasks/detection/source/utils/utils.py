"""General utilities shared by training and inference."""

from __future__ import annotations

import json
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration and record its directory."""
    source = Path(path).expanduser().resolve()
    with source.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise TypeError("config root must be a mapping")
    config["_config_path"], config["_config_dir"] = str(source), str(source.parent)
    return config


def resolve_path(config: dict[str, Any], value: str | Path) -> Path:
    """Resolve a path relative to the configuration file."""
    path = Path(value).expanduser()
    return (
        path if path.is_absolute() else (Path(config["_config_dir"]) / path).resolve()
    )


def resolve_device(value: str) -> torch.device:
    """Create a torch device and validate CUDA availability."""
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable: {value}")
    return device


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_run_dir(config: dict[str, Any]) -> Path:
    """Create a unique timestamped run directory and copy the source config."""
    experiment = config["experiment"]
    root = resolve_path(config, experiment["output_dir"])
    prefix = str(experiment.get("name", "default")).strip() or "default"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = root / f"{prefix}_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = root / f"{prefix}_{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True)
    config["_run_dir"] = str(candidate.resolve())
    source_config = config.get("_config_path")
    if source_config and Path(source_config).is_file():
        shutil.copy2(source_config, candidate / "config.yaml")
    else:
        import yaml
        visible_config = {key: value for key, value in config.items() if not key.startswith("_")}
        (candidate / "config.yaml").write_text(
            yaml.safe_dump(visible_config, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    return candidate


def _latest_run_dir(config: dict[str, Any]) -> Path:
    """Resolve the most recently created run matching the configured experiment."""
    experiment = config["experiment"]
    root = resolve_path(config, experiment["output_dir"])
    prefix = str(experiment.get("name", "default")).strip() or "default"
    matches = [path for path in root.glob(f"{prefix}_*") if path.is_dir()] if root.exists() else []
    if not matches:
        return root / prefix
    return max(matches, key=lambda path: (path.stat().st_mtime_ns, path.name))


def output_dir(config: dict[str, Any], stage: str) -> Path:
    """Return an artifact directory within the active or latest timestamped run."""
    run_dir = Path(config["_run_dir"]) if config.get("_run_dir") else _latest_run_dir(config)
    return run_dir / stage


def checkpoint_path(config: dict[str, Any]) -> Path:
    """Return the configured best-checkpoint path."""
    directory = output_dir(config, "train")
    if "_fold" in config:
        directory = directory / f"fold_{int(config['_fold'])}"
    return directory / config["training"].get("checkpoint_name", "best.pt")


def load_checkpoint(
    path: Path, model: torch.nn.Module, config: dict[str, Any], device: torch.device
) -> torch.nn.Module:
    """Load model weights from a checkpoint."""
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(payload.get("model", payload))
    return model


def move_to_device(value: Any, device: torch.device) -> Any:
    """Move nested tensors, mappings and sequences to a device."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def config_table(config: dict[str, Any]) -> str:
    """Format the resolved configuration as readable rows."""
    rows = []

    def walk(value: Any, prefix: str = ""):
        """Flatten nested configuration values into key-value rows."""
        if isinstance(value, dict):
            for key, item in value.items():
                if not str(key).startswith("_"):
                    walk(item, f"{prefix}.{key}".strip("."))
        else:
            rows.append((prefix, value))

    walk(config)
    width = max((len(key) for key, _ in rows), default=1)
    return "\n".join(f"{key:<{width}} | {value}" for key, value in rows)


def save_training_manifest(config: dict[str, Any], path: Path) -> None:
    """Save the resolved training configuration."""
    write_json(path, config)


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write a UTF-8 JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
