# 安装 GrayAI

GrayAI 提供 PyTorch 训练日志、随机种子、早停和推理工具。需要 Python 3.10+ 和 PyTorch 2.6+。

在仓库根目录执行以下命令，安装当前代码和 Rich 进度条。

```bash
python -m pip install -e ".[progress]"
```

按需选择 `numpy`、`progress`、`swanlab`、`tensorboard` 或 `wandb`，也可用 `all` 安装全部扩展。

| 扩展 | 用途 |
| --- | --- |
| numpy | 同步设置 NumPy 全局随机种子 |
| progress | 用 Rich 显示进度与模型参数表 |
| swanlab | 创建 SwanLab 实验，默认离线运行 |
| tensorboard | 自动创建 SummaryWriter |
| wandb | 使用自己创建的 W&B 实验 |

```python
from grayai.utils import system_info

print(system_info())
```
