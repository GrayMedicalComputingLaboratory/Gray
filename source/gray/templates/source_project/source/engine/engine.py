"""Two reusable epoch functions for every initialized task."""

from __future__ import annotations

from typing import Any

import torch
from model.model import forward_model
from tqdm.auto import tqdm
from utils.font import blue_bold, green_bold, red_bold
from utils.utils import move_to_device


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    metric_fn,
    device: torch.device,
    config: dict[str, Any],
    epoch: int = 0,
    ema_callback=None,
) -> dict[str, float]:
    """Run one training epoch with optional AMP, EMA and colored metrics."""
    model.train()
    amp_enabled = bool(config["training"].get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    totals: dict[str, float] = {}
    samples = 0
    progress = tqdm(loader, desc=blue_bold(f"Epoch {epoch + 1} train"), leave=False)
    for batch in progress:
        images = move_to_device(batch["image"], device)
        targets = move_to_device(batch.get("target"), device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = forward_model(model, images, targets)
            loss = criterion(outputs, targets)
        if amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if ema_callback is not None:
            ema_callback.update(model)
        batch_size = len(images)
        samples += batch_size
        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach()) * batch_size
        metrics = metric_fn(outputs, targets)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * batch_size
        metric_text = " ".join(
            green_bold(f"{key}={value:.4f}") for key, value in metrics.items()
        )
        progress.set_postfix_str(
            f"{red_bold(f'loss={float(loss.detach()):.4f}')} {metric_text}".strip()
        )
    if samples == 0:
        raise RuntimeError("loader produced no samples")
    return {key: value / samples for key, value in totals.items()}


def valid_one_epoch(
    model,
    loader,
    criterion,
    metric_fn,
    device: torch.device,
    config: dict[str, Any],
    epoch: int = 0,
) -> dict[str, float]:
    """Run one validation epoch with optional AMP and colored tqdm metrics."""
    model.eval()
    amp_enabled = bool(config["training"].get("amp", False)) and device.type == "cuda"
    totals: dict[str, float] = {}
    samples = 0
    progress = tqdm(loader, desc=blue_bold(f"Epoch {epoch + 1} valid"), leave=False)
    with torch.inference_mode():
        for batch in progress:
            images = move_to_device(batch["image"], device)
            targets = move_to_device(batch.get("target"), device)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = forward_model(model, images, targets)
                loss = criterion(outputs, targets)
            batch_size = len(images)
            samples += batch_size
            totals["loss"] = totals.get("loss", 0.0) + float(loss.detach()) * batch_size
            metrics = metric_fn(outputs, targets)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value) * batch_size
            metric_text = " ".join(
                green_bold(f"{key}={value:.4f}") for key, value in metrics.items()
            )
            progress.set_postfix_str(
                f"{red_bold(f'loss={float(loss.detach()):.4f}')} {metric_text}".strip()
            )
    if samples == 0:
        raise RuntimeError("loader produced no samples")
    return {key: value / samples for key, value in totals.items()}
