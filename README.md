# GrayAI

Independent Components, Unified Ecosystem.

GrayAI provides modular PyTorch engineering utilities. The package is in
[`src/grayai`](src/grayai). See the [installation guide](docs/getting_started/install.md),
[component recipes](docs/user_guide/components.md), [API reference](https://graymedicalcomputinglaboratory.github.io/Gray/) and [中文说明](README.zh-CN.md).

```bash
uv pip install .
```

```python
from grayai.callbacks import EarlyStopping

stop = EarlyStopping(patience=1)
assert [stop.step(x) for x in (0.5, 0.6, 0.7)] == [False, False, True]
```
