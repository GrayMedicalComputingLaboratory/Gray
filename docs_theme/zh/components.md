# 组件示例

## 加载本地环境变量

在初始化日志或其他服务前调用 `activate_env()`。默认读取当前工作目录下的 `.env`，保留已有变量。日志只显示文件名和数量。

```python
from grayai.utils import activate_env

loaded = activate_env()
```

只想覆盖项目名称时，可以使用 `activate_env(keys=["PROJECT_NAME"], override=True)`。设置对当前进程及之后启动的子进程生效。命令和变量引用按原文保留。

## 可复现的批次顺序

`seed_everything` 返回独立的 CPU 生成器。`seed_worker` 根据 PyTorch 分配的种子初始化各 worker 的 Python 和 NumPy 随机状态。

```python
import torch
from torch.utils.data import DataLoader
from grayai.callbacks import seed_everything, seed_worker

loader = DataLoader(
    torch.arange(16), batch_size=4, shuffle=True, num_workers=2,
    generator=seed_everything(42), worker_init_fn=seed_worker,
)
```

## 验证后早停

允许连续一次没有改善，第二次时停止。

```python
from grayai.callbacks import EarlyStopping

stop = EarlyStopping(mode="min", patience=1)
assert [stop.step(x) for x in (0.4, 0.5, 0.6)] == [False, False, True]
```

## 保留最优检查点

`writer` 决定保存格式。`step` 只在入选时调用 `model.state_dict`。请使用独立目录，写入成功后会删除被淘汰的旧文件。示例用临时目录，退出后自动清空。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from grayai.callbacks import ModelCheckpoint

def write(path, state, *, step):
    torch.save({"step": step, "model": state}, path)

model = torch.nn.Linear(8, 2)
with TemporaryDirectory() as directory:
    keep = ModelCheckpoint(Path(directory), mode="min", k=1, writer=write)
    first = keep.step(0.42, 0, model.state_dict)
    best = keep.step(0.35, 1, model.state_dict)
    assert best.is_file() and not first.exists()
```

使用 `with OnExceptionCheckpoint(path, writer).capture(state, step=step):` 包裹训练代码。代码块抛出异常时，组件会尝试保存检查点，随后重新抛出原异常。可通过 `save_error` 查看写入失败原因。

## 切片和体数据推理

2.5D 保持切片顺序，本例预测中间层。3D 对整个体数据进行变换并将预测映射回原坐标。

```python
import torch
from grayai.inference import tta

volume = torch.randn(2, 1, 5, 32, 48)
slices = volume[:, 0]
center = tta(lambda x: x[:, 2:3], slices, mode="2.5d")
torch.testing.assert_close(center, volume[:, :, 2])

mask = tta(torch.sigmoid, volume, mode="3d", space="probabilities")
torch.testing.assert_close(mask, volume.sigmoid())
```
