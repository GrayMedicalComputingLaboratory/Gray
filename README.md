# GrayAI

[API reference](https://graymedicalcomputinglaboratory.github.io/Gray/) · [PyPI](https://pypi.org/project/grayai/) · [中文](README.zh-CN.md)

GrayAI provides standalone PyTorch tools for reproducible experiments, training logs, checkpoint recovery and test-time augmentation. Use them in your own training loop with Python 3.10+ and PyTorch 2.6+.

```bash
python -m pip install -U grayai
```

## Try test-time augmentation

This example uses a sigmoid as a minimal predictor. Replace it with your model in evaluation mode and choose the matching output space.

```python
import torch
from grayai import seed_everything
from grayai.inference import tta
from grayai.utils import resolve_device

seed_everything(42)
image = torch.randn(2, 1, 32, 48, device=resolve_device())
mask = tta(torch.sigmoid, image, mode="2d", space="probabilities")
assert mask.shape == image.shape
```

## Upgrade to 0.4.1

Use `help(seed_everything)` or the bilingual API reference to check arguments, return values and side effects.

- Replace `spatial_tta` imports and calls with `tta`. Choose `mode="2d"`, `"2.5d"` or `"3d"`. Existing custom `views` still work when you omit `mode`.
- Import `seed_everything` directly from `grayai`. It now seeds NumPy when installed. Pass `numpy=False` to preserve its global random state.
- When upgrading from 0.2.0, replace `grayai.registry` lookups with direct imports.

## Common tasks

| Task | API |
| --- | --- |
| Inspect hardware and release unused memory | [system_info, resolve_device, release_memory](https://graymedicalcomputinglaboratory.github.io/Gray/api/utils/) |
| Summarize model parameters before training | [RichModelSummary](https://graymedicalcomputinglaboratory.github.io/Gray/api/callbacks/#grayai.callbacks.RichModelSummary) |
| Load compatible weights or resume a run | [load_pretrained, training_state, resume_training](https://graymedicalcomputinglaboratory.github.io/Gray/api/io/) |
| Align augmented predictions | [tta](https://graymedicalcomputinglaboratory.github.io/Gray/api/inference/#grayai.inference.tta) |

Install `grayai[progress]` for Rich tables or `grayai[swanlab]` for SwanLab logging.
