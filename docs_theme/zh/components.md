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

## 每次优化器更新后执行 EMA

训练前创建 `ema = EMA(model, decay=0.999)`。每次 `optimizer.step()` 成功更新参数后调用一次 `ema.step()`。梯度累积期间尚未更新参数，或混合精度训练跳过了本次更新时，也应跳过 EMA。默认每步保留上次平均权重的 99.9%，加入当前权重的 0.1%。BatchNorm 统计量直接复制。EMA 不调整学习率。

验证或单独导出平均权重时，使用 `ema.finalize()` 返回的模型。要断点续训，创建 `SaveCheckpoint` 时设置 `format="ckpt"`，保存时传入原训练模型和 `ema_model=ema`。恢复模型和优化器后，以相同衰减系数创建 EMA，再调用 `ema.load_state_dict(state["ema_model"])`。同一个检查点也可以同时传入 `swa_model=swa`。

## 保存权重与恢复 SWA

每次验证后调用一次 `save()`。默认 `strategy="best_last"` 只写最佳和最新两份，`strategy="all"` 还会保留每轮快照，方便训练后离线平均。使用独立目录，切换策略不会清理旧文件。

`format="pt"` 保存模型的 state_dict，`"torchscript"` 导出可脚本化模型的推理副本。恢复训练时用 `"ckpt"`，显式传入需要保存的对象。分布式训练中由主进程写入，传入解包后的模型。

每轮最后一次优化器更新后调用 `swa.step(epoch)`。它从第 1 轮开始平均权重，返回 True 时由 SWALR 接管学习率。传入 `swa_model=swa` 可保存完整回调状态。示例用原模型的验证损失选择最佳检查点。实际训练请使用持久目录。若有 BatchNorm，训练结束后调用 `swa.finalize(train_loader)` 刷新统计量。

```python
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from grayai.callbacks import SWA, SaveCheckpoint

model = torch.nn.Linear(8, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
swa = SWA(model, optimizer, start_epoch=1, swa_lr=0.01)

with TemporaryDirectory() as folder:
    saver = SaveCheckpoint(folder, strategy="best_last", format="ckpt", mode="min")
    for epoch in range(3):
        optimizer.zero_grad()
        loss = model(torch.ones(4, 8)).square().mean()
        loss.backward()
        optimizer.step()
        if not swa.step(epoch):
            scheduler.step()
        with torch.no_grad():
            score = model(torch.zeros(2, 8)).square().mean().item()
        saver.save(
            model, epoch=epoch, score=score,
            optimizer=optimizer, scheduler=scheduler, swa_model=swa,
        )

    state = torch.load(Path(folder) / "last.ckpt", weights_only=True)
    model.load_state_dict(state["model"])
    scheduler.load_state_dict(state["scheduler"])
    swa.load_state_dict(state["swa_model"])
    optimizer.load_state_dict(state["optimizer"])
    saver.load_state_dict(state)
    next_epoch = state["epoch"] + 1
    assert swa.swa_model.n_averaged.item() == 2
    swa_model = swa.finalize()
```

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
