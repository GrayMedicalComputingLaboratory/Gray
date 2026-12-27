"""Save epoch weights, resumable checkpoints or scripted inference models."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, Protocol

from grayai._monitor import improved, metric_value, validate_monitor

if TYPE_CHECKING:
    import torch
    from torch import nn


class StateSource(Protocol):
    """A component that supplies a checkpoint state mapping."""

    def state_dict(self) -> Mapping[str, Any]: ...


class SaveCheckpoint:
    """Save last and best after validation, optionally keeping each epoch.

    Args:
        directory: Dedicated output directory for one training run.
        mode: Maximize the score by default. Use "min" for loss. Ties keep the earlier best.
        format: "pt" and "pkl" both save model.state_dict() with torch.save.
            Use "ckpt" for training state or "torchscript" for inference.
        save_strategy: "best_last" keeps two files. "all" also keeps each epoch.
        min_delta: Absolute improvement must exceed this non-negative threshold.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        mode: Literal["min", "max"] = "max",
        format: Literal["pt", "pkl", "ckpt", "torchscript"] = "pt",
        save_strategy: Literal["best_last", "all"] = "best_last",
        min_delta: float = 0.0,
    ) -> None:
        self.min_delta = validate_monitor(mode, min_delta)
        if format not in ("pt", "pkl", "ckpt", "torchscript"):
            raise ValueError("format must be pt, pkl, ckpt or torchscript")
        self.directory = Path(directory)
        self.mode: Literal["min", "max"] = mode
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
        score: float | torch.Tensor,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: StateSource | None = None,
        swa_model: StateSource | None = None,
        ema_model: StateSource | None = None,
        scaler: StateSource | None = None,
    ) -> dict[str, Path]:
        """Save the current epoch and update best only on strict improvement.

        Args:
            model: Model whose score was measured. For ckpt use the training model.
            epoch: Nonnegative epoch number.
            score: Finite real number or single-element validation tensor.
            optimizer: Optional optimizer to include in a ckpt.
            scheduler: Optional learning-rate or SWA scheduler to include in a ckpt.
            swa_model: SWA object with state_dict(), including PyTorch AveragedModel.
            ema_model: EMA object with state_dict(), including PyTorch AveragedModel.
            scaler: Optional gradient scaler to include in a ckpt.

        Returns:
            Paths written this call, keyed by last, best (if improved) and epoch (if enabled).
        """
        import torch

        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        score = metric_value(score, "score")
        extra = {
            "optimizer": optimizer,
            "scheduler": scheduler,
            "swa_model": swa_model,
            "ema_model": ema_model,
            "scaler": scaler,
        }
        if self.format != "ckpt" and any(obj is not None for obj in extra.values()):
            raise ValueError("training state requires format='ckpt'")

        is_best = improved(score, self.best_score, self.mode, self.min_delta)
        paths = {"last": self.directory / f"last.{self.format}"}
        if is_best:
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
                    "min_delta": self.min_delta,
                    "best_score": score if is_best else self.best_score,
                    "best_epoch": epoch if is_best else self.best_epoch,
                    **{k: obj.state_dict() for k, obj in extra.items() if obj is not None},
                }
                torch.save(state, source)
            for key, path in paths.items():
                if key != "last":
                    copyfile(source, Path(tmp) / path.name)
            for path in reversed(paths.values()):
                (Path(tmp) / path.name).replace(path)
        if is_best:
            self.best_score, self.best_epoch = score, epoch
        return paths

    def state_dict(self) -> dict[str, Any]:
        """Get the comparison state independently of the model weights.

        Returns:
            A dictionary with mode, min_delta, best_score and best_epoch.
        """
        return {
            "mode": self.mode,
            "min_delta": self.min_delta,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore the best score before resuming in the same run directory.

        Args:
            state: Dictionary loaded from last.ckpt with the same mode and min_delta. Older states default to 0.

        Returns:
            None. Restores best_score and best_epoch only. Load model and optimizer separately.
        """
        self.best_score, self.best_epoch = self._parse_best(state)

    def _parse_best(self, state: Mapping[str, Any]) -> tuple[float | None, int | None]:
        """Validate comparison state before changing any training objects."""
        score, epoch = state.get("best_score"), state.get("best_epoch")
        if state.get("mode") != self.mode or state.get("min_delta", 0.0) != self.min_delta:
            raise ValueError("incompatible checkpoint mode or min_delta")
        if "best_score" in state and "best_epoch" in state and score is None and epoch is None:
            return None, None
        if (
            not isinstance(score, (float, int))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not isinstance(epoch, int)
            or isinstance(epoch, bool)
            or epoch < 0
        ):
            raise ValueError("invalid best score, epoch or mode")
        return float(score), epoch
