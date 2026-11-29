"""Evaluate the best checkpoint on the same deterministic holdout split."""
from .inference import load_model
from .training import _load_data, _run_epoch


def validate(config: dict) -> dict:
    model, device, checkpoint = load_model(config)
    _, valid_loader = _load_data(config)
    return {"checkpoint": str(checkpoint), **_run_epoch(model, valid_loader, None, device)}
