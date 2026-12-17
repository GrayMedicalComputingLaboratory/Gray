# <img src="https://graymedicalcomputinglaboratory.github.io/Gray/assets/gray-logo-preview-dark.jpg" alt="GrayMedicalImagingLabtory" width="100"> GrayAI

[API reference](https://graymedicalcomputinglaboratory.github.io/Gray/)

GrayAI is a PyTorch training and inference framework developed by **GrayMedicalImagingLabtory**. **The framework is under active development.** You can use its components independently in your existing training loop.

Requires Python 3.10+ and PyTorch 2.6+.

| Module | Use it for |
| --- | --- |
| `grayai.callbacks` | Seeding, EMA and SWA weight averaging, early stopping, checkpoints, logging and timing |
| `grayai.inference` | Batch and streaming inference, out-of-fold (OOF) prediction collection, 2D / 2.5D / 3D TTA, blending and voting |
| `grayai.dicom` | Windowing, HU, resampling, slicing, partial metadata redaction and NIfTI export (`dicom` extra) |
| `grayai.wsi` | Thumbnails, MPP, patch streaming and CLAM-style heatmaps with Gaussian blur (`wsi` extra) |
| `grayai.utils` | Project snapshots, configuration trees, argument parsing in scripts and Jupyter, and loading `.env` |

## Installation

```bash
pip install grayai
```

## Training progress

`progress_bar` is an alias for `grayai.callbacks.ProgressBar` and accepts the same arguments.

```python
from grayai.callback import progress_bar

bar = progress_bar(total=3)
for step in range(1, 4):
    bar.step(step)
bar.close()
```

## Test-time augmentation

This example uses sigmoid as a pixelwise predictor. When using your own model, call `model.eval()` first and choose `space` to match its output.

```python
import torch
from grayai import seed_everything
from grayai.inference import tta

generator = seed_everything(42)
image = torch.randn(2, 1, 32, 48, generator=generator)
mask = tta(torch.sigmoid, image, mode="2d", space="probabilities")
assert mask.shape == image.shape
```

## Weight averaging and checkpoints

Call `ema.step()` after each successful optimizer update and `swa.step(epoch)` at the end of each epoch. You can use either independently. To resume training, use `format="ckpt"` and pass the training model to `save()` along with `ema_model=ema`, `swa_model=swa`, or both.

`SaveCheckpoint` keeps `best.pt` and `last.pt` by default. Choose `save_strategy="all"` to also keep each epoch.

## Collect out-of-fold predictions

Import `OOF` from `grayai.inference` and create `oof = OOF(summary=True)` once before the fold loop. Keep returning just the score from `valid_one_epoch()`. After training each fold, load its `best.pt` and run inference on that fold's validation set. Call `oof.update(fold, preds, targets, ids)` for each batch. Targets and IDs are optional.

After all folds, `result = oof.compute()` prints sample counts and returns predictions, folds, targets and IDs in update order. Use `result.ids` to match the original rows. Export scalar or vector predictions with `oof.save("oof.csv")`.

## Experiment snapshots and configuration

Run this from your project root. Scripts read command-line arguments and Jupyter uses parser defaults. Pass explicit arguments with `parse_args(parser, ["--epochs", "5"])`.

```python
import argparse
from grayai.utils import log_config, parse_args, snapshot

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
args = parse_args(parser)
log_config(args)
saved = snapshot(".", "outputs")
```

Use `log_config("config")` to display JSON and YAML files recursively. Snapshots go to `outputs/snapshot` with numbered directories on repeat runs. Logs mask common credential fields. Snapshots preserve file contents, so review configs and notebook outputs before sharing.
