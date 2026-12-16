# GrayAI

[API reference](https://graymedicalcomputinglaboratory.github.io/Gray/) · [中文](README.zh-CN.md)

GrayAI provides training logs, seeding, early stopping and inference tools for PyTorch. It requires Python 3.10+ and PyTorch 2.6+.

| Module | Use it for |
| --- | --- |
| `grayai.callbacks` | Seeding, early stopping, checkpoint retention, logs and timing |
| `grayai.inference` | Batch and streaming prediction, 2D / 2.5D / 3D TTA, blending and voting |
| `grayai.utils` | Software versions, optional imports, byte formatting, logging and timing |

## Installation

Install the current checkout from the repository root.

```bash
python -m pip install -e .
```

Choose any of `numpy`, `progress`, `swanlab`, `tensorboard` and `wandb`, or install `all` for every extra.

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

Supply a `writer(path, state, step=...)` function for `ModelCheckpoint` and `OnExceptionCheckpoint`. See the [component recipes](docs/user_guide/components.md).
