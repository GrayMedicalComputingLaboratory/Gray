"""Load PyTorch weights and resume GrayAI training checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import torch
    from torch import nn

    from .save import SaveCheckpoint


class StateTarget(Protocol):
    """A component that can restore its own saved state."""

    def load_state_dict(self, state: dict[str, Any], /) -> object: ...


def _read(source: str | Path | Mapping[str, Any]) -> Mapping[str, Any]:
    import torch

    if isinstance(source, Mapping):
        return source
    data = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(data, Mapping):
        raise ValueError("expected a state dict or checkpoint mapping")
    return data


def load_weights(
    model: nn.Module,
    source: str | Path | Mapping[str, Any],
    *,
    strict: bool = True,
) -> dict[str, list[str]]:
    """Load model weights from a raw state dict or a common checkpoint wrapper.

    Args:
        model: Existing model to update in place. Its device and training mode are retained.
        source: File path or mapping. Accepts raw weights or a model, state_dict or
            model_state_dict entry. Files are loaded on CPU with weights_only=True.
        strict: Require an exact match by default. False skips incompatible tensor
            shapes and allows missing or extra keys. No matching weights raises an error.

    Returns:
        Lists of missing, unexpected and mismatched keys. Mismatched keys have
        different tensor shapes and are excluded from the missing list.
    """
    import torch
    from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

    state = _read(source)
    for name in ("model", "state_dict", "model_state_dict"):
        if isinstance(state.get(name), Mapping):
            state = state[name]
            break
    if not all(isinstance(key, str) for key in state):
        raise ValueError("weight names must be strings")

    expected = model.state_dict()
    weights = dict(state)
    # Strip only a shared wrapper prefix, preserving real submodules named model.
    while weights and not weights.keys() & expected.keys():
        prefix = next(iter(weights)).partition(".")[0] + "."
        if prefix not in ("module.", "_orig_mod.", "model.") or not all(
            key.startswith(prefix) for key in weights
        ):
            break
        consume_prefix_in_state_dict_if_present(weights, prefix)

    common = weights.keys() & expected.keys()
    mismatched = sorted(
        key
        for key in common
        if isinstance(expected[key], torch.Tensor)
        and (
            not isinstance(weights[key], torch.Tensor) or weights[key].shape != expected[key].shape
        )
    )
    report = {
        "missing": sorted(expected.keys() - weights.keys()),
        "unexpected": sorted(weights.keys() - expected.keys()),
        "mismatched": mismatched,
    }
    if strict and any(report.values()):
        raise ValueError(f"incompatible model weights: {report}")
    if not common.difference(mismatched) and (weights or expected):
        raise ValueError("no compatible weights")
    for key in mismatched:
        del weights[key]
    model.load_state_dict(weights, strict=strict)
    return report


def resume_training(
    model: nn.Module,
    source: str | Path | Mapping[str, Any],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: StateTarget | None = None,
    scaler: StateTarget | None = None,
    ema_model: StateTarget | None = None,
    swa_model: StateTarget | None = None,
    checkpoint: SaveCheckpoint | None = None,
) -> int:
    """Restore a GrayAI training checkpoint into initialized objects.

    Args:
        model: Base training model with the saved architecture.
        source: SaveCheckpoint ckpt file or its loaded mapping, including model and epoch.
        optimizer: Matching optimizer, restored last to retain the saved learning rates.
        scheduler: Initialized learning rate scheduler associated with the optimizer.
        scaler: Mixed precision gradient scaler to restore.
        ema_model: EMA callback or averaged model of the same kind used when saving.
        swa_model: SWA callback or averaged model of the same kind used when saving.
        checkpoint: SaveCheckpoint with the same mode and min_delta to restore best score and epoch.

    Returns:
        The next epoch number (saved epoch plus one). Only supplied objects are
        restored. Missing requested states raise ValueError before weights are loaded.
    """
    state = _read(source)
    epoch = state.get("epoch")
    if (
        isinstance(epoch, bool)
        or not isinstance(epoch, int)
        or epoch < 0
        or not isinstance(state.get("model"), Mapping)
    ):
        raise ValueError("expected a training checkpoint with model and epoch")
    components = {
        "scheduler": scheduler,
        "scaler": scaler,
        "ema_model": ema_model,
        "swa_model": swa_model,
        "optimizer": optimizer,
    }
    for key, obj in components.items():
        if obj is not None and not isinstance(state.get(key), Mapping):
            raise ValueError(f"checkpoint lacks {key} state")
    if checkpoint is not None:
        checkpoint._parse_best(state)
    load_weights(model, state["model"])
    for key, obj in components.items():
        if obj is not None:
            obj.load_state_dict(state[key])
    if checkpoint is not None:
        checkpoint.load_state_dict(state)
    return epoch + 1
