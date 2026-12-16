# 安装 GrayAI

需要 Python 3.10 或更高版本。请先根据运行平台安装 PyTorch 2.6 或更高版本，再从项目根目录执行以下命令。

```bash
uv pip install .
```

发布到 PyPI 后，可使用 `pip install grayai`。按需安装扩展时，例如 `uv pip install ".[vision,visualization]"`，只会加入所选功能的依赖。安装全部扩展可运行 `uv pip install ".[all]"`。

| 可选扩展 | 功能 |
| --- | --- |
| vision, numpy | 图像编解码与数组转换 |
| yaml, cache | 配置文件与带文件锁的下载 |
| evaluation | 分组分层划分、概率校准与置信区间 |
| profiling | 进程常驻内存统计 |
| visualization, graph | Matplotlib 绘图与 Graphviz 图形 |
| progress, tensorboard, wandb | 进度显示与训练日志 |

将 Graphviz 图形渲染为文件时，系统还需要安装 Graphviz 可执行程序。

## 验证安装

下面的示例允许一次验证损失未改善。第二次连续未改善时，`step` 返回 `True`。

```python
from grayai.callbacks import EarlyStopping

stop = EarlyStopping(patience=1, mode="min")
assert [stop.step(x) for x in (2., 3., 4.)] == [False, False, True]
```

旧版 Gray 命令行工具与模板保存在仓库历史版本 v0.5.1 中，GrayAI 发行包不包含这些文件。
