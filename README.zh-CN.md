# GrayAI

面向 PyTorch 的独立工程组件库。模型、评分函数和训练流程由使用者提供。

使用 Python 3.10 及以上版本，在仓库根目录执行 `uv pip install .`。发布后可使用 `pip install grayai`。可选功能按需安装，例如 `uv pip install ".[vision,visualization]"`。

```python
from grayai.callbacks import EarlyStopping

stop = EarlyStopping(patience=1)
assert [stop.step(x) for x in (0.5, 0.6, 0.7)] == [False, False, True]
```

详见[安装说明](docs/getting_started/install.md)、[组件使用指南](docs/user_guide/components.md)和 [API 文档](https://graymedicalcomputinglaboratory.github.io/Gray/)。
