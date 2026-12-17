# <img src="https://graymedicalcomputinglaboratory.github.io/Gray/assets/gray-logo-preview-dark.jpg" alt="GrayMedicalImagingLabtory" width="100"> GrayAI

[API reference](https://graymedicalcomputinglaboratory.github.io/Gray/)

GrayAI is a PyTorch training and inference framework developed by **GrayMedicalImagingLabtory**. **The framework is under active development.** You can use its components independently in your existing training loop.

Requires Python 3.10+ and PyTorch 2.6+.

| Module | Use it for |
| --- | --- |
| `grayai.callbacks` | Seeding, EMA and SWA weight averaging, early stopping, checkpoints, logging and timing |
| `grayai.inference` | Batch, streaming and out-of-fold (OOF) prediction, 2D / 2.5D / 3D TTA, blending and voting |
| `grayai.dicom` | Windowing, HU, resampling, slicing, partial metadata redaction and NIfTI export (`dicom` extra) |
| `grayai.wsi` | Thumbnails, MPP, patch streaming and CLAM-style heatmaps with Gaussian blur (`wsi` extra) |
| `grayai.utils` | Load settings from `.env` with `activate_env()` |

## Installation

```bash
pip install grayai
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
