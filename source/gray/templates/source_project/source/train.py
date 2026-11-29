"""Fold-aware training entrypoint for the initialized task."""
from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data.data_utils import build_loader, validate_fold_csvs
from engine.engine import train_one_epoch, valid_one_epoch
from loss.loss import build_loss
from metric.metric import build_metrics
from model.model import build_model
from utils.callback import EMA, SWA, early_stop, save_checkpoint
from utils.font import green_bold
from utils.logger import ExperimentLogger, setup_logging
from utils.optimizer import build_optimizer, build_scheduler
from utils.utils import (
    config_table,
    create_run_dir,
    load_config,
    output_dir,
    resolve_device,
    save_training_manifest,
    seed_everything,
)

from validation.oof import run_oof

_LOGGER = logging.getLogger(__name__)


def _train_fold(config: dict[str, Any], fold: int, device: torch.device) -> dict[str, Any]:
    """Train and validate one fold, saving artifacts in its own directory."""
    fold_config = copy.deepcopy(config)
    fold_config["_fold"] = fold
    seed_everything(int(config["training"].get("seed", 42)) + fold)
    fold_dir = output_dir(fold_config, "train") / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    manifest = fold_dir / "training_manifest.json"
    save_training_manifest(fold_config, manifest)
    _LOGGER.info("fold=%s configuration\n%s", fold, config_table(fold_config))
    model = build_model(fold_config).to(device)
    train_loader = build_loader(fold_config, "train")
    valid_loader = build_loader(fold_config, "valid")
    criterion = build_loss(fold_config)
    metric_fn = build_metrics(fold_config)
    optimizer = build_optimizer(model, fold_config)
    scheduler = build_scheduler(optimizer, fold_config)
    logging_config = fold_config.setdefault("logging", {})
    for backend in ("wandb", "swanlab"):
        settings = logging_config.setdefault(backend, {})
        if settings.get("enabled", False):
            base_name = settings.get("name") or fold_config["experiment"]["name"]
            settings["name"] = f"{base_name}-fold-{fold}"
    logger = ExperimentLogger(fold_config)
    training = fold_config["training"]
    best_score = float("-inf")
    best_metrics: dict[str, float] = {}
    best_model = model
    checkpoint = fold_dir / training.get("checkpoint_name", "best.pt")
    policy = str(training.get("save_policy", "best")).lower()
    if policy not in {"best", "every", "best_and_final"}:
        raise ValueError("training.save_policy must be best, every, or best_and_final")
    auto_oof = bool(training.get("auto_oof", False))
    early_options = training.get("early_stopping", {})
    early_state: dict[str, Any] = {}
    swa_options = training.get("swa", {})
    ema_options = training.get("ema", {})
    swa_enabled = bool(swa_options.get("enabled", False))
    ema_enabled = bool(ema_options.get("enabled", False))
    if swa_enabled and ema_enabled:
        raise ValueError("Enable either SWA or EMA, not both")
    ema_callback = EMA(model, decay=float(ema_options.get("decay", 0.999))) if ema_enabled else None
    swa_start = int(swa_options.get("start_epoch", 5))
    if swa_enabled and swa_start < 1:
        raise ValueError("training.swa.start_epoch must be at least 1")
    swa_callback = (
        SWA(
            model,
            optimizer,
            learning_rate=float(swa_options.get("learning_rate", 1e-4)),
            anneal_epochs=int(swa_options.get("anneal_epochs", 5)),
        )
        if swa_enabled
        else None
    )
    epochs = int(training.get("epochs", 1))
    if epochs < 1:
        raise ValueError("training.epochs must be at least 1")
    last_epoch = -1
    try:
        for epoch in range(epochs):
            last_epoch = epoch
            train_metrics = train_one_epoch(
                model, train_loader, optimizer, criterion, metric_fn, device,
                fold_config, epoch, ema_callback=ema_callback,
            )
            raw_valid_metrics = valid_one_epoch(
                model, valid_loader, criterion, metric_fn, device, fold_config, epoch
            )
            valid_metrics = raw_valid_metrics
            checkpoint_model = model
            if ema_callback is not None:
                valid_metrics = valid_one_epoch(
                    ema_callback.model, valid_loader, criterion, metric_fn,
                    device, fold_config, epoch,
                )
                logger.log(
                    {f"ema_valid/{key}": value for key, value in valid_metrics.items()},
                    step=epoch,
                )
                checkpoint_model = ema_callback.model
            if swa_callback is not None and epoch + 1 >= swa_start:
                swa_callback.update(model)
            elif scheduler is not None:
                scheduler.step(epoch)
            logger.log(
                {f"train/{key}": value for key, value in train_metrics.items()}
                | {f"valid/{key}": value for key, value in valid_metrics.items()},
                step=epoch,
            )
            if policy == "every":
                save_checkpoint(
                    fold_dir / f"epoch_{epoch + 1:03d}.pt", checkpoint_model,
                    fold_config, epoch=epoch, metrics=valid_metrics,
                )
            monitor = next((key for key in valid_metrics if key != "loss"), "loss")
            score = valid_metrics[monitor] if monitor != "loss" else -valid_metrics[monitor]
            if score > best_score:
                best_score = score
                best_metrics = dict(valid_metrics)
                best_model = checkpoint_model
                if policy in {"best", "best_and_final"} or auto_oof:
                    save_checkpoint(checkpoint, checkpoint_model, fold_config,
                                    epoch=epoch, metrics=valid_metrics)
            early_monitor = str(early_options.get("monitor") or monitor)
            if early_options.get("enabled", False):
                if early_monitor not in valid_metrics:
                    raise ValueError(
                        f"early-stopping metric {early_monitor!r} is missing for fold {fold}"
                    )
                early_mode = str(
                    early_options.get("mode")
                    or ("min" if early_monitor == "loss" else "max")
                ).lower()
                if early_stop(
                    valid_metrics[early_monitor], early_state,
                    patience=int(early_options.get("patience", 5)),
                    mode=early_mode,
                    min_delta=float(early_options.get("min_delta", 0.0)),
                ):
                    _LOGGER.info("fold=%s early stopping at epoch=%s", fold, epoch + 1)
                    break
        if swa_callback is not None and swa_callback.model.n_averaged.item() > 0:
            swa_callback.update_batch_norm(train_loader, device)
            swa_metrics = valid_one_epoch(
                swa_callback.model, valid_loader, criterion, metric_fn,
                device, fold_config, last_epoch + 1,
            )
            logger.log({f"swa_valid/{key}": value for key, value in swa_metrics.items()}, step=last_epoch + 1)
            monitor = next((key for key in swa_metrics if key != "loss"), "loss")
            swa_score = swa_metrics[monitor] if monitor != "loss" else -swa_metrics[monitor]
            if swa_score > best_score:
                best_score = swa_score
                best_metrics = dict(swa_metrics)
                best_model = swa_callback.model.module
                if policy in {"best", "best_and_final"} or auto_oof:
                    save_checkpoint(checkpoint, best_model, fold_config,
                                    epoch=last_epoch, metrics=swa_metrics)
            if policy == "best_and_final":
                save_checkpoint(fold_dir / "final.pt", swa_callback.model.module,
                                fold_config, epoch=last_epoch, metrics=swa_metrics)
        elif policy == "best_and_final":
            save_checkpoint(fold_dir / "final.pt", best_model, fold_config,
                            epoch=last_epoch, metrics=best_metrics)
    finally:
        logger.finish()
    return {
        "fold": fold,
        "best_score": best_score,
        "metrics": best_metrics,
        "checkpoint": str(checkpoint),
        "manifest": str(manifest),
    }


def train(
    config: dict[str, Any],
    *,
    fold: int | None = None,
    gpu_index: int | None = None,
) -> dict[str, Any]:
    """Train one selected fold or all configured folds and log their summary."""
    setup_logging()
    fold_count = int(config.get("data", {}).get("folds", 5))
    if fold_count < 2:
        raise ValueError("data.folds must be at least 2")
    folds = list(range(1, fold_count + 1)) if fold is None else [int(fold)]
    if config.get("training", {}).get("auto_oof", False) and fold is not None:
        raise ValueError("training.auto_oof requires training all folds; omit --fold")
    invalid = [item for item in folds if item < 1 or item > fold_count]
    if invalid:
        raise ValueError(f"fold number must be between 1 and {fold_count}: {invalid}")
    if gpu_index is None:
        device = resolve_device(str(config["training"].get("device", "cpu")))
    else:
        if gpu_index < 0:
            raise ValueError("GPU index must be a non-negative integer")
        if not torch.cuda.is_available() or gpu_index >= torch.cuda.device_count():
            raise ValueError(f"CUDA GPU index {gpu_index} is not available")
        device = torch.device(f"cuda:{gpu_index}")
        torch.cuda.set_device(device)
    for current_fold in folds:
        fold_config = copy.deepcopy(config)
        fold_config["_fold"] = current_fold
        leak_summary = validate_fold_csvs(fold_config, current_fold)
        _LOGGER.info("fold=%s leakage_check=passed summary=%s", current_fold, leak_summary)
    run_dir = create_run_dir(config)
    _LOGGER.info("experiment=%s run_dir=%s", config["experiment"].get("name", "default"), run_dir)
    results = [
        _train_fold(config, current_fold, device) for current_fold in folds
    ]
    oof_paths = None
    if config.get("training", {}).get("auto_oof", False):
        oof_paths = run_oof(config, results, device)
        _LOGGER.info("OOF predictions saved: %s", oof_paths)
    metric_names = sorted({name for result in results for name in result["metrics"]})
    summary = {
        name: {
            "mean": float(np.mean([result["metrics"][name] for result in results if name in result["metrics"]])),
            "std": float(np.std([result["metrics"][name] for result in results if name in result["metrics"]])),
        }
        for name in metric_names
    }
    _LOGGER.info("fold_summary=%s", summary)
    _LOGGER.info("%s", green_bold(f"Training completed successfully: {len(results)} fold(s)"))
    return {"folds": results, "summary": summary, "device": str(device), "oof": oof_paths}


def main() -> None:
    """Parse training options and run the selected fold set."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--fold", type=int, default=None, help="1-based fold number; omit to train all folds")
    parser.add_argument("--device", "--devide", dest="gpu_index", type=int, default=None,
                        help="CUDA GPU index (also accepts the legacy spelling --devide)")
    args = parser.parse_args()
    result = train(load_config(args.config), fold=args.fold, gpu_index=args.gpu_index)
    _LOGGER.info("result=%s", result)


if __name__ == "__main__":
    main()
