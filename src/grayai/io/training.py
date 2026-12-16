"""Transfer learning and checkpoint restoration for caller-owned training loops."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn

from grayai.utils import capture_rng_state, restore_rng_state

from .checkpoint import PathLike, load_checkpoint


def load_pretrained(model: nn.Module, source: PathLike | Mapping[str, Any]) -> dict[str, list[str]]:
    """Load matching tensors, preferring exact keys over removing wrapper prefixes.

    Args:
        model: Model whose weights will be loaded or saved.
        source: Path or mapping with raw weights, state_dict, model_state_dict or model. Exact
            keys take priority before stripping module. and _orig_mod. prefixes.

    Returns:
        Four sorted key lists. loaded names the tensors copied into the model, missing lists
        absent target keys, mismatched lists target keys with different shapes, and unexpected
        lists unknown source keys. At least one tensor must match.
    """
    raw = (
        source
        if isinstance(source, Mapping)
        else torch.load(source, map_location="cpu", weights_only=True)
    )
    if not isinstance(raw, Mapping):
        raise ValueError("expected a weight mapping")
    if raw.get("format") == "grayai":
        raw = raw["state"]
    for field in ("state_dict", "model_state_dict", "model"):
        if isinstance(raw.get(field), Mapping):
            raw = raw[field]
            break

    target = model.state_dict()
    matched: dict[str, Tensor] = {}
    seen = set()
    mismatch, unexpected = [], []
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, Tensor):
            raise ValueError("expected named tensors")
        name = key
        while name not in target and name.startswith(("module.", "_orig_mod.")):
            name = name.split(".", 1)[1]
        if name not in target:
            unexpected.append(key)
            continue
        if name in seen:
            raise ValueError(f"duplicate weight after removing prefixes: {name}")
        seen.add(name)
        if target[name].shape != value.shape:
            mismatch.append(name)
        else:
            matched[name] = value
    if not matched:
        raise ValueError("no compatible weights")
    model.load_state_dict(matched, strict=False)
    return {
        "loaded": sorted(matched),
        "missing": sorted(set(target) - seen),
        "mismatched": sorted(mismatch),
        "unexpected": sorted(unexpected),
    }


def training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    scheduler: Any = None,
    scaler: Any = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Collect state for immediate use with save_checkpoint or ModelCheckpoint.

    Args:
        model: Model whose weights will be loaded or saved.
        optimizer: Optimizer bound to model parameters. Keep parameter group order unchanged on
            resume.
        epoch: Nonnegative epoch to start from on resume. No increment is applied.
        scheduler: Optional learning rate scheduler. Construct it with the optimizer before
            resuming.
        scaler: Optional AMP GradScaler instance.
        generator: Independent generator supplied to DataLoader. Its state will be saved and
            restored.

    Returns:
        A mapping with epoch, model, optimizer and rng plus any supplied scheduler, scaler and
        generator states. Save it immediately because state tensors may share storage with the
        live model.
    """
    if type(epoch) is not int or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    state: dict[str, Any] = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": capture_rng_state(),
    }
    for key, item in (("scheduler", scheduler), ("scaler", scaler)):
        if item is not None:
            state[key] = item.state_dict()
    if generator is not None:
        state["generator"] = generator.get_state()
    return state


def resume_training(
    path: PathLike,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    scheduler: Any = None,
    scaler: Any = None,
    generator: torch.Generator | None = None,
    restore_rng: bool = True,
) -> dict[str, int]:
    """Restore training components from a GrayAI checkpoint.

    Args:
        path: Path to training_state saved by save_checkpoint.
        model: Model whose weights will be loaded or saved.
        optimizer: Optimizer bound to model parameters. Keep parameter group order unchanged on
            resume.
        scheduler: Optional learning rate scheduler. Construct it with the optimizer before
            resuming.
        scaler: Optional AMP GradScaler instance.
        generator: Independent generator supplied to DataLoader. Its state will be saved and
            restored.
        restore_rng: Restore global random states. This does not affect the explicitly supplied
            generator.

    Returns:
        A dictionary containing epoch and step exactly as saved, with no increment. The model,
        optimizer and supplied components are restored in place.
    """
    checkpoint = load_checkpoint(path)
    state = checkpoint["state"]
    if type(state.get("epoch")) is not int or state["epoch"] < 0:
        raise ValueError("missing or invalid epoch")
    if not {"model", "optimizer"} <= state.keys() or (restore_rng and "rng" not in state):
        raise ValueError("incomplete training state")
    components = {"scheduler": scheduler, "scaler": scaler, "generator": generator}
    for key, obj in components.items():
        if (obj is not None) != (key in state):
            raise ValueError(f"checkpoint and supplied {key} do not match")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    if generator is not None:
        generator.set_state(state["generator"])
    if restore_rng:
        restore_rng_state(state["rng"])
    return {"epoch": state["epoch"], "step": checkpoint["step"]}
