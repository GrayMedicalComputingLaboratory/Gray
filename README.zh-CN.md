# GrayAI

[API reference](https://graymedicalcomputinglaboratory.github.io/Gray/) · [English](README.md)

GrayAI 提供 PyTorch 训练日志、随机种子、早停和推理工具。需要 Python 3.10+ 和 PyTorch 2.6+。

| 模块 | 功能 |
| --- | --- |
| `grayai.callbacks` | 随机种子、早停、检查点保留策略、日志、计时 |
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

`ModelCheckpoint` 和 `OnExceptionCheckpoint` 需要传入 `writer(path, state, step=...)`。示例见[组件指南](docs/user_guide/components.md)。
