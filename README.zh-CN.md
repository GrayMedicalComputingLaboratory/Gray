# <img src="docs/assets/gray-logo-preview-dark.jpg" alt="GrayMedicalImagingLabtory" width="100"> GrayAI

[API reference](https://graymedicalcomputinglaboratory.github.io/Gray/) · [English](README.md)

GrayAI 是由 **GrayMedicalImagingLabtory** 开发的 PyTorch 训练与推理框架。**框架仍在完善中**，你可以按需将各组件接入现有训练循环。

运行环境要求 Python 3.10+ 和 PyTorch 2.6+。

| 模块 | 功能 |
| --- | --- |
| `grayai.callbacks` | 随机种子、EMA 和 SWA 权重平均、早停、检查点、日志与计时 |
| `grayai.inference` | 单批与流式预测、2D / 2.5D / 3D TTA、预测融合与投票 |
| `grayai.utils` | 用 `activate_env()` 加载 `.env` 中的环境变量 |

## 安装

在仓库根目录安装当前源码。

```bash
python -m pip install -e .
```

按需选择 `numpy`、`progress`、`swanlab`、`tensorboard` 或 `wandb`，也可用 `all` 安装全部扩展。

## 测试时增强

下面用 sigmoid 演示灰度图像的逐像素预测。换成自己的模型时，先调用 `model.eval()`，并根据输出选择 `space`。

```python
import torch
from grayai import seed_everything
from grayai.inference import tta

generator = seed_everything(42)
image = torch.randn(2, 1, 32, 48, generator=generator)
mask = tta(torch.sigmoid, image, mode="2d", space="probabilities")
assert mask.shape == image.shape
```

## 权重平均与检查点

每次优化器成功更新参数后调用 `ema.step()`，每轮结束时调用 `swa.step(epoch)`。两者可独立使用。要恢复训练，可用 `format="ckpt"` 保存训练模型，并按需向 `save()` 传入 `ema_model=ema` 或 `swa_model=swa`，也可以同时传入两者。

`SaveCheckpoint` 默认保留 `best.pt` 和 `last.pt`，使用 `strategy="all"` 可额外保留每轮权重。示例见[组件指南](docs/user_guide/components.md)。
