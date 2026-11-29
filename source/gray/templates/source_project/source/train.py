from __future__ import annotations

import argparse
import logging

from data.data_utils import build_loader
from engine.engine import train_one_epoch, valid_one_epoch
from loss.loss import build_loss
from metric.metric import build_metrics
from model.model import build_model
from utils.logger import ExperimentLogger, setup_logging
from utils.optimizer import build_optimizer, build_scheduler
from utils.utils import (
    checkpoint_path,
    config_table,
    load_config,
    output_dir,
    resolve_device,
    save_checkpoint,
    save_training_manifest,
    seed_everything,
)

_LOGGER = logging.getLogger(__name__)


def train(config: dict) -> dict:
    """Run training and validation for the initialized task."""
    setup_logging()
    seed_everything(int(config["training"].get("seed", 42)))
    _LOGGER.info("configuration\n%s", config_table(config))
    manifest = output_dir(config, "train") / "training_manifest.json"
    save_training_manifest(config, manifest)
    device = resolve_device(config["training"].get("device", "cpu"))
    model = build_model(config).to(device)
    train_loader, valid_loader = (
        build_loader(config, "train"),
        build_loader(config, "valid"),
    )
    criterion, metric_fn = build_loss(config), build_metrics(config)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    logger = ExperimentLogger(config)
    best_score = float("-inf")
    checkpoint = checkpoint_path(config)
    policy = str(config["training"].get("save_policy", "best"))
    try:
        for epoch in range(int(config["training"].get("epochs", 1))):
            train_metrics = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                metric_fn,
                device,
                config,
                epoch,
            )
            valid_metrics = valid_one_epoch(
                model, valid_loader, criterion, metric_fn, device, config, epoch
            )
            if scheduler is not None:
                scheduler.step(epoch)
            logger.log(
                {f"train/{key}": value for key, value in train_metrics.items()}
                | {f"valid/{key}": value for key, value in valid_metrics.items()},
                step=epoch,
            )
            if policy == "every":
                save_checkpoint(
                    output_dir(config, "train") / f"epoch_{epoch + 1:03d}.pt",
                    model,
                    config,
                    epoch=epoch,
                    metrics=valid_metrics,
                )
            score = valid_metrics.get(
                "accuracy", valid_metrics.get("dice", -valid_metrics.get("loss", 0.0))
            )
            if score > best_score:
                best_score = score
                if policy in {"best", "best_and_final"}:
                    save_checkpoint(
                        checkpoint, model, config, epoch=epoch, metrics=valid_metrics
                    )
        if policy == "best_and_final":
            save_checkpoint(
                output_dir(config, "train") / "final.pt",
                model,
                config,
                epoch=int(config["training"].get("epochs", 1)) - 1,
            )
    finally:
        logger.finish()
    return {
        "best_score": best_score,
        "checkpoint": str(checkpoint),
        "manifest": str(manifest),
        "save_policy": policy,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.yaml")
    args = parser.parse_args()
    _LOGGER.info("result=%s", train(load_config(args.config)))
