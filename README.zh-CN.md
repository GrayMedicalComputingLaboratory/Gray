# GrayAI

[API reference](https://graymedicalcomputinglaboratory.github.io/Gray/) · [PyPI](https://pypi.org/project/grayai/) · [English](README.md)

GrayAI 提供可独立调用的 PyTorch 工具，支持实验复现、训练日志、断点续训和测试时增强。可直接放进自己的训练循环，需 Python 3.10+ 和 PyTorch 2.6+。

```bash
python -m pip install -U grayai
```

## 试用测试时增强

下面用 sigmoid 模拟预测函数。使用自己的模型时，先调用 `model.eval()`，并按模型输出选择 `space`。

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

## 升级到 0.4.1

通过 `help(seed_everything)` 或中英文 API 文档查看输入参数、返回值和对现有对象的修改。

- 将 `spatial_tta` 的导入和调用改为 `tta`。通过 `mode` 选择 `"2d"`、`"2.5d"` 或 `"3d"`。原有的自定义 `views` 调用继续可用，省略 `mode` 即可。
- 可以从 `grayai` 直接导入 `seed_everything`。若已安装 NumPy，默认会设置其全局随机种子。要保留当前状态，传入 `numpy=False`。
- 从 0.2.0 升级时，将 `grayai.registry` 查找替换为直接导入。

## 常用工具

| 用途 | API |
| --- | --- |
| 查看硬件、选择设备和释放闲置内存 | [system_info、resolve_device、release_memory](https://graymedicalcomputinglaboratory.github.io/Gray/api/utils/) |
| 训练前查看模型参数表 | [RichModelSummary](https://graymedicalcomputinglaboratory.github.io/Gray/api/callbacks/#grayai.callbacks.RichModelSummary) |
| 加载匹配权重或恢复训练 | [load_pretrained、training_state、resume_training](https://graymedicalcomputinglaboratory.github.io/Gray/api/io/) |
| 对齐并融合增强预测 | [tta](https://graymedicalcomputinglaboratory.github.io/Gray/api/inference/#grayai.inference.tta) |

安装 `grayai[progress]` 可使用 Rich 表格，安装 `grayai[swanlab]` 可记录 SwanLab 日志。
