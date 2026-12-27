<p align="center">
  <img src="docs/assets/gray-wordmark-gradient.png" alt="GrayMedicalImagingLabtory" width="210">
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
  <a href="https://github.com/jermmy19998/pytorch_hydra_template">参考模板</a> &nbsp;
  <a href="https://github.com/jermmy19998/pytorch_hydra_template/blob/main/.pre-commit-config.yaml"><img alt="pre-commit enabled" src="https://img.shields.io/badge/pre--commit-enabled-FAB040?logo=pre-commit"></a>
  <a href="https://github.com/jermmy19998/pytorch_hydra_template/blob/main/LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-green"></a>
</p>

<p align="center">
  <a href="https://graymedicalcomputinglaboratory.github.io/Gray/?lang=zh-CN">API reference</a> · <a href="https://github.com/GrayMedicalComputingLaboratory/Gray/blob/main/README.md">English</a>
</p>

GrayAI 是由 **GrayMedicalImagingLabtory** 开发的 PyTorch 训练与推理框架。**框架仍在完善中**，你可以按需将各组件接入现有训练循环。

运行环境要求 Python 3.10+ 和 PyTorch 2.6+。

| 模块 | 功能 |
| --- | --- |
| `grayai.callbacks` | EMA 和 SWA 权重平均、早停、配置树、日志、进度与计时 |
| `grayai.checkpoint` | 保存和加载权重、恢复训练 |
| `grayai.evaluation` | 折外预测（OOF）与各折统计 |
| `grayai.inference` | 单批与流式推理、2D / 2.5D / 3D TTA、预测融合与投票 |
| `grayai.dicom` | 调窗、HU 转换、重采样、切片、部分元数据清理与 NIfTI 导出（可选依赖 `dicom`） |
| `grayai.wsi` | 缩略图、MPP、流式切块与支持高斯模糊的 CLAM 风格热图（可选依赖 `wsi`） |
| `grayai.utils` | 随机种子、代码快照、脚本与 Jupyter 参数解析、加载 `.env` |

## 安装

```bash
pip install grayai
```

## 训练进度条

```python
from grayai.callbacks import ProgressBar

bar = ProgressBar(total=3)
for step in range(1, 4):
    bar.step(step)
bar.close()
```

## 测试时增强

下面用 sigmoid 演示灰度图像的逐像素预测。换成自己的模型时，先调用 `model.eval()`，并根据输出选择 `space`。

```python
import torch
from grayai.utils import seed_everything
from grayai.inference import TTA

generator = seed_everything(42)
image = torch.randn(2, 1, 32, 48, generator=generator)
mask = TTA(torch.sigmoid, image, mode="2d", space="probabilities")
assert mask.shape == image.shape
```

## 权重平均与检查点

每次优化器成功更新参数后调用 `ema.step()`，每轮结束时调用 `swa.step(epoch)`。两者可独立使用。要恢复训练，可用 `format="ckpt"` 保存训练模型，并按需向 `save()` 传入 `ema_model=ema` 或 `swa_model=swa`，也可以同时传入两者。

从 `grayai.checkpoint` 导入 `SaveCheckpoint`、`load_weights` 和 `resume_training`。`SaveCheckpoint` 默认保留 `best.pt` 和 `last.pt`。设置 `format="pkl"` 后，权重保存为 `best.pkl` 和 `last.pkl`，内容仍为 PyTorch 的 `state_dict`。使用 `save_strategy="all"` 可额外保留每轮权重。

## 收集折外预测（OOF）

在交叉验证循环前从 `grayai.evaluation` 导入 `OOF`，创建一次 `oof = OOF(output_dir="outputs", summary=True)`。每折加载最佳权重后，直接复用验证函数的返回值。

```python
score, loss, logits, targets = valid_one_epoch(model, valid_loader)
oof(fold, logits, targets, score=score, loss=loss)
```

每次调用都会返回累计结果，并写入 `oof.csv`（逐样本预测）和 `oof_summary.csv`（各折样本数、分数、损失、跨折均值及总体标准差）。`summary` 只控制终端打印。重复传入同一折会整折替换，分批收集请用 `update()`。新实例从空集合开始，会覆盖输出目录中的同名文件。

## 实验快照与配置

在项目根目录运行以下代码。脚本读取命令行参数，Jupyter 默认使用解析器的默认值。也可通过 `resolve_jupyter_args(parser, ["--epochs", "5"])` 显式指定参数。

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

用 `print_config("config")` 递归展示 JSON 和 YAML 配置。快照保存在 `outputs/snapshot`，重复运行时自动编号。日志会遮蔽常见密钥字段，快照文件保留原文。分享前请检查配置和 Notebook 输出。

## 断点续训与环境记录

使用 `grayai.checkpoint.load_weights(model, "best.pt")` 加载权重。续训时用 `SaveCheckpoint(format="ckpt", directory="outputs")` 保存模型和所需组件，再用 `resume_training(model, "outputs/last.ckpt", optimizer=optimizer, checkpoint=saver)` 获取下一轮编号。仅恢复显式传入的组件。

用 `get_environment_info()` 查看环境，或用 `save_metadata("outputs")` 写入 `metadata.json`。医学图像可使用 `grayai.dicom.normalize_intensity(image, method="zscore")`，也支持 `minmax` 和 `percentile`。

## 训练循环中的调用顺序

| 方法 | 调用时机 | 效果 |
| --- | --- | --- |
| `ema.step()` | 每次优化器成功更新后 | 更新指数移动平均权重。 |
| `swa.step(epoch)` | 每轮最后一次优化器更新后 | 从 `start_epoch` 起更新平均权重和 SWALR。 |
| `bar.record(stage, scores)` | 训练或验证阶段结束时 | 暂存 train 和 val 指标供 `bar.end_epoch()` 汇总，其他阶段直接打印。 |
| `saver.save(model, epoch=epoch, score=score)` | 每次验证后，在退出循环前 | 写入最新权重，成绩改善时更新最佳权重。 |
| `stop.step(score)` | 每次验证一次 | 返回是否早停，耐心值按验证次数计算。 |
| `oof.update(fold, preds, targets)` | 分批收集时，每个验证批次一次 | 在内存中追加 CPU 副本，使用 `oof.save(path)` 导出预测。 |
| `oof(fold, logits, targets, score=score, loss=loss)` | 每折载入最佳权重并重新验证后调用一次 | 替换该折结果，写入预测和汇总两个 CSV 文件。 |

`EarlyStopping` 和 `SaveCheckpoint` 请使用相同的 `mode` 和 `min_delta`，两者均默认 `mode="max"`、`min_delta=0.0`。**以前依赖早停默认值监控 loss 的脚本，请显式设置 `mode="min"`。** 支持有限实数和单元素张量。平分或改善幅度刚好等于阈值均不算改善。恢复旧检查点时请用 `min_delta=0.0`。

进度条、SWA 和权重保存请传入同一个 epoch。进度条不再自动加一，建议用 `range(1, epochs + 1)`。传入 0 时显示 00，保存编号为 0。恢复训练返回已保存编号加一。

从 `grayai.callbacks` 导入 `ProgressBar` 和 `print_config`。`print_config` 打印配置树并返回 `None`。
