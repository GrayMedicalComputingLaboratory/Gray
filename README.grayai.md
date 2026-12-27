<p align="center">
  <img src="https://graymedicalcomputinglaboratory.github.io/Gray/assets/gray-wordmark-gradient.png" alt="GrayMedicalImagingLabtory" width="210">
</p>

<h1 align="center">GrayAI</h1>

<p align="center">
  <a href="https://github.com/GrayMedicalComputingLaboratory/Gray/blob/main/pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch 2.6+" src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&amp;logoColor=white"></a>
  <a href="https://docs.astral.sh/ruff/"><img alt="Code style: Ruff" src="https://img.shields.io/badge/Code_style-Ruff-261230?logo=ruff"></a>
  <a href="https://github.com/GrayMedicalComputingLaboratory/Gray/pulls"><img alt="PRs welcome" src="https://img.shields.io/badge/PRs-welcome-brightgreen"></a>
  <a href="https://github.com/GrayMedicalComputingLaboratory/Gray/graphs/contributors"><img alt="Contributors" src="https://img.shields.io/github/contributors/GrayMedicalComputingLaboratory/Gray"></a>
</p>

<p align="center">
  <a href="https://github.com/jermmy19998/pytorch_hydra_template">Reference template</a> &nbsp;
  <a href="https://github.com/jermmy19998/pytorch_hydra_template/blob/main/.pre-commit-config.yaml"><img alt="pre-commit enabled" src="https://img.shields.io/badge/pre--commit-enabled-FAB040?logo=pre-commit"></a>
  <a href="https://github.com/jermmy19998/pytorch_hydra_template/blob/main/LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-green"></a>
</p>

<p align="center">
  <a href="https://graymedicalcomputinglaboratory.github.io/Gray/">API reference</a> · <a href="https://github.com/GrayMedicalComputingLaboratory/Gray/blob/main/README.zh-CN.md">中文</a>
</p>

GrayAI is a PyTorch training and inference framework developed by **GrayMedicalImagingLabtory**. **The framework is under active development.** You can use its components independently in your existing training loop.

Requires Python 3.10+ and PyTorch 2.6+.

| Module | Use it for |
| --- | --- |
| `grayai.callbacks` | EMA and SWA averaging, early stopping, configuration trees, logging, progress and timing |
| `grayai.checkpoint` | Save and load weights and resume training |
| `grayai.evaluation` | Out-of-fold (OOF) predictions and fold summaries |
| `grayai.inference` | Batch and streaming inference, 2D / 2.5D / 3D TTA, blending and voting |
| `grayai.dicom` | Windowing, HU, resampling, slicing, partial metadata redaction and NIfTI export (`dicom` extra) |
| `grayai.wsi` | Thumbnails, MPP, patch streaming and CLAM-style heatmaps with Gaussian blur (`wsi` extra) |
| `grayai.utils` | Seeding, project snapshots, argument parsing in scripts and Jupyter, and loading `.env` |

## Installation

```bash
pip install grayai
```

## Training progress

```python
from grayai.callbacks import ProgressBar

bar = ProgressBar(total=3)
for step in range(1, 4):
    bar.step(step)
bar.close()
```

## Test-time augmentation

This example uses sigmoid as a pixelwise predictor. When using your own model, call `model.eval()` first and choose `space` to match its output.

```python
import torch
from grayai.utils import seed_everything
from grayai.inference import TTA

generator = seed_everything(42)
image = torch.randn(2, 1, 32, 48, generator=generator)
mask = TTA(torch.sigmoid, image, mode="2d", space="probabilities")
assert mask.shape == image.shape
```

## Weight averaging and checkpoints

Call `ema.step()` after each successful optimizer update and `swa.step(epoch)` at the end of each epoch. You can use either independently. To resume training, use `format="ckpt"` and pass the training model to `save()` along with `ema_model=ema`, `swa_model=swa`, or both.

Import `SaveCheckpoint`, `load_weights` and `resume_training` from `grayai.checkpoint`. `SaveCheckpoint` keeps `best.pt` and `last.pt` by default. Use `format="pkl"` to save the same PyTorch state dict as `best.pkl` and `last.pkl`. Choose `save_strategy="all"` to also keep each epoch.

## Collect out-of-fold predictions

Before the fold loop, import `OOF` from `grayai.evaluation` and create one instance with `oof = OOF(output_dir="outputs", summary=True)`. After loading each fold’s best checkpoint, reuse the validation outputs.

```python
score, loss, logits, targets = valid_one_epoch(model, valid_loader)
oof(fold, logits, targets, score=score, loss=loss)
```

Each call returns the cumulative result and writes `oof.csv` (sample predictions) and `oof_summary.csv` (counts, scores, losses, mean and population standard deviation). The console table is optional. Repeating a fold replaces it. Use `update()` for batches. A new instance starts empty and replaces existing files in its output directory.

## Experiment snapshots and configuration

Run this from your project root. Scripts read command-line arguments and Jupyter uses parser defaults. Pass explicit arguments with `resolve_jupyter_args(parser, ["--epochs", "5"])`.

```python
import argparse
from grayai.callbacks import print_config
from grayai.utils import resolve_jupyter_args, snapshot

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
args = resolve_jupyter_args(parser)
print_config(args)
saved = snapshot(".", "outputs")
```

Use `print_config("config")` to display JSON and YAML files recursively. Snapshots go to `outputs/snapshot` with numbered directories on repeat runs. Logs mask common credential fields. Snapshots preserve file contents, so review configs and notebook outputs before sharing.

## Training recovery and runtime details

Use `grayai.checkpoint.load_weights(model, "best.pt")` to load weights. For training recovery, save the model and required components with `SaveCheckpoint(directory="outputs", format="ckpt")`. Call `resume_training(model, "outputs/last.ckpt", optimizer=optimizer, checkpoint=saver)` to get the next epoch. Only supplied components are restored.

Inspect the runtime with `get_environment_info()` or write `metadata.json` with `save_metadata("outputs")`. Normalize an image with `grayai.dicom.normalize_intensity(image, method="zscore")`, or select `minmax` or `percentile`.

## When to call each method

| Method | When to call it | Effect |
| --- | --- | --- |
| `ema.step()` | After each successful optimizer update | Update the exponential average. |
| `swa.step(epoch)` | After the last optimizer update of each epoch | Update the average and SWALR from `start_epoch`. |
| `bar.record(stage, scores)` | After training or validation | Collect values for `bar.end_epoch()`. Other stages print immediately. |
| `saver.save(model, epoch=epoch, score=score)` | After validation, before breaking the loop | Write the latest checkpoint and update the best on improvement. |
| `stop.step(score)` | Once per validation | Return whether to stop. Patience counts validation checks. |
| `oof.update(fold, preds, targets)` | Per validation batch | Append CPU copies in memory. Use `oof.save(path)` to export predictions. |
| `oof(fold, logits, targets, score=score, loss=loss)` | Once per fold after reloading the best model | Replace that fold and write both CSV files. |

Use the same `mode` and `min_delta` for `EarlyStopping` and `SaveCheckpoint`. Both default to `mode="max"` and `min_delta=0.0`. **If you monitored loss with the previous early stopping default, set `mode="min"` explicitly.** Both accept a finite number or a single-element tensor. Ties and changes exactly equal to the threshold do not count. When restoring older checkpoints, use `min_delta=0.0`.

Pass the same epoch to the display, SWA and checkpoint. The display no longer adds one. Use `range(1, epochs + 1)` to start at 1. Passing 0 displays 00 and stores 0. Resuming returns the saved epoch plus one.

Import `ProgressBar` and `print_config` from `grayai.callbacks`. `print_config` displays a configuration tree and returns `None`.
