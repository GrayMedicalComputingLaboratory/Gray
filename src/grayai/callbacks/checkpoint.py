"""Save epoch weights, resumable checkpoints or scripted inference models."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any, Literal

import torch
from torch import nn

from .ema import EMA
from .swa import SWA


class SaveCheckpoint:
    """Save last and best after validation, optionally keeping each epoch.

    Args:
        directory: Dedicated output directory for one training run.
        mode: Maximize the score by default. Use "min" for loss. Ties keep the earlier best.
        format: "pt" and "pkl" both save model.state_dict() with torch.save.
            Use "ckpt" for training state or "torchscript" for inference.
        save_strategy: "best_last" keeps two files. "all" also keeps each epoch.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        mode: Literal["min", "max"] = "max",
        format: Literal["pt", "pkl", "ckpt", "torchscript"] = "pt",
        save_strategy: Literal["best_last", "all"] = "best_last",
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode must be min or max")
        if format not in ("pt", "pkl", "ckpt", "torchscript"):
            raise ValueError("format must be pt, pkl, ckpt or torchscript")
        self.directory = Path(directory)
        self.mode = mode
        self.format = format
        if save_strategy not in ("best_last", "all"):
            raise ValueError("save_strategy must be best_last or all")
        self.save_strategy = save_strategy
        self.best_score: float | None = None
        self.best_epoch: int | None = None

    def save(
        self,
        model: nn.Module,
        *,
        epoch: int,
        score: float,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        swa_model: nn.Module | SWA | None = None,
        ema_model: nn.Module | EMA | None = None,
        scaler: Any = None,
    ) -> dict[str, Path]:
        """Save the current epoch and update best only on strict improvement.

        Args:
            model: Model whose score was measured. For ckpt use the training model.
            epoch: Nonnegative epoch number.
            score: Finite validation metric in the configured direction.
            optimizer: Optional optimizer to include in a ckpt.
            scheduler: Optional learning-rate or SWA scheduler to include in a ckpt.
            swa_model: SWA callback or PyTorch AveragedModel to save in a ckpt.
            ema_model: EMA callback to save decay and weights, or a PyTorch AveragedModel.
            scaler: Optional gradient scaler to include in a ckpt.

        Returns:
            Paths written this call, keyed by last, best (if improved) and epoch (if enabled).
        """
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        if isinstance(score, bool) or not math.isfinite(score):
            raise ValueError("score must be finite")
        score = float(score)
        extra = {
            "optimizer": optimizer,
            "scheduler": scheduler,
            "swa_model": swa_model,
            "ema_model": ema_model,
            "scaler": scaler,
        }
        if self.format != "ckpt" and any(obj is not None for obj in extra.values()):
            raise ValueError("training state requires format='ckpt'")

        improved = self.best_score is None or (
            score < self.best_score if self.mode == "min" else score > self.best_score
        )
        paths = {"last": self.directory / f"last.{self.format}"}
        if improved:
            paths["best"] = self.directory / f"best.{self.format}"
        if self.save_strategy == "all":
            paths["epoch"] = self.directory / f"epoch-{epoch}.{self.format}"

        # Serialize once. Stage all copies before replacing any complete file.
        self.directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.directory) as tmp:
            source = Path(tmp) / paths["last"].name
            if self.format == "torchscript":
                scripted = torch.jit.script(deepcopy(model).eval())
                torch.jit.save(scripted, str(source))
            elif self.format in ("pt", "pkl"):
                torch.save(model.state_dict(), source)
            else:
                state = {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "score": score,
                    "mode": self.mode,
                    "best_score": score if improved else self.best_score,
                    "best_epoch": epoch if improved else self.best_epoch,
                    **{k: obj.state_dict() for k, obj in extra.items() if obj is not None},
                }
                torch.save(state, source)
            for key, path in paths.items():
                if key != "last":
                    copyfile(source, Path(tmp) / path.name)
            for path in reversed(paths.values()):
                (Path(tmp) / path.name).replace(path)
        if improved:
            self.best_score, self.best_epoch = score, epoch
        return paths

    def state_dict(self) -> dict[str, Any]:
        """Get the comparison state independently of the model weights.

        Returns:
            A dictionary with mode, best_score and best_epoch.
        """
        return {"mode": self.mode, "best_score": self.best_score, "best_epoch": self.best_epoch}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the best score before resuming in the same run directory.

        Args:
            state: Dictionary loaded from last.ckpt with the same comparison mode.

        Returns:
            None. Restores best_score and best_epoch only. Load model and optimizer separately.
        """
        score, epoch = state.get("best_score"), state.get("best_epoch")
        if state == {"mode": self.mode, "best_score": None, "best_epoch": None}:
            self.best_score = self.best_epoch = None
            return
        if (
            state.get("mode") != self.mode
            or not isinstance(score, (float, int))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not isinstance(epoch, int)
            or isinstance(epoch, bool)
            or epoch < 0
        ):
            raise ValueError("invalid best score, epoch or mode")
        self.best_score, self.best_epoch = float(score), epoch
