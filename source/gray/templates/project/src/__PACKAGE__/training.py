from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from gray.core.config import resolve_path
from gray.experiment import artifact_dir
from gray.runtime import resolve_device, seed_everything, seed_worker, torch_generator

from .data import ImageClassificationDataset, read_rows, split_rows
from .model import create_model


def _load_data(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    data = config["data"]
    rows = read_rows(resolve_path(config, data["train_csv"]), {data["image_column"], data["target_column"]})
    train_rows, valid_rows = split_rows(
        rows, data["target_column"], config["model"]["num_classes"],
        data["validation_size"], config["train"]["seed"],
    )
    common = dict(
        image_root=resolve_path(config, data["image_root"]),
        image_column=data["image_column"],
        target_column=data["target_column"],
        image_size=int(config["model"]["image_size"]),
    )
    loader_args = dict(batch_size=int(config["train"]["batch_size"]), num_workers=int(data["num_workers"]))
    return (
        DataLoader(ImageClassificationDataset(train_rows, **common), shuffle=True, generator=torch_generator(config["train"]["seed"]), worker_init_fn=seed_worker, **loader_args),
        DataLoader(ImageClassificationDataset(valid_rows, **common), shuffle=False, **loader_args),
    )


def _run_epoch(model, loader, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total = 0
    loss_fn = torch.nn.CrossEntropyLoss()
    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["target"].to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_fn(logits, targets)
        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * len(targets)
        total_correct += (logits.argmax(1) == targets).sum().item()
        total += len(targets)
    return {"loss": total_loss / total, "accuracy": total_correct / total}


def train(config: dict[str, Any]) -> dict[str, Any]:
    epochs = config["train"]["epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("train.epochs must be a positive integer")
    seed_everything(config["train"]["seed"])
    device = resolve_device(config["train"]["device"])
    train_loader, valid_loader = _load_data(config)
    model = create_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["train"]["learning_rate"]))
    best_accuracy = -1.0
    output = artifact_dir(config, "train", create=True)
    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(model, train_loader, optimizer, device)
        valid_metrics = _run_epoch(model, valid_loader, None, device)
        print(f"epoch={epoch} train={train_metrics} valid={valid_metrics}")
        if valid_metrics["accuracy"] > best_accuracy:
            best_accuracy = valid_metrics["accuracy"]
            torch.save({"model": model.state_dict(), "config": config}, output / config["train"]["checkpoint_name"])
    return {"best_validation_accuracy": best_accuracy, "checkpoint": str(output / config["train"]["checkpoint_name"])}
