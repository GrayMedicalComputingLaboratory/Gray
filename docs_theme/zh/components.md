# 组件示例

## 检查设备与释放闲置内存

```python
import torch
from grayai.utils import release_memory, resolve_device, system_info

print(system_info(detailed=True))
device = resolve_device()
batch = torch.ones(4, 8, device=device)
del batch
release_memory(device=device)
```

CUDA 编译版本不能说明当前 GPU 是否可用，请查看详细报告中的 `cuda_available`。建议在任务之间先删除引用，再清理缓存。也可以写 `model, optimizer = release_memory(model, optimizer)`，这两个变量会在函数返回后置空。其他引用仍会保留对象。

## 固定训练随机种子

在创建模型和数据加载器前调用一次。每次重复实验都要重新获取生成器，复用同一个生成器会继续消耗随机序列。

```python
from grayai import seed_everything
from grayai.data import make_loader
from grayai.utils import seed_worker
from torch import arange
from torch.utils.data import TensorDataset

generator = seed_everything(42, deterministic=True)
dataset = TensorDataset(arange(12))
loader = make_loader(dataset, batch_size=4, shuffle=True,
                     generator=generator, worker_init_fn=seed_worker)
```

使用多个工作进程时，设置 `num_workers` 并保留 `worker_init_fn`。默认还会设置已安装的 NumPy 的全局随机种子。要沿用旧版主进程行为，传入 `numpy=False`。独立的 `np.random.default_rng` 需要单独传入种子。确定性模式可能降低速度，且无法保证跨设备或跨版本结果完全相同。

### 在 DDP 中区分各进程的随机序列

初始化进程组后，先用相同种子创建模型，再开启 `rank_offset=True`，让各进程的 Dropout 使用不同的随机序列。将返回的生成器传给数据加载器，区分各进程的数据增强随机序列。未初始化进程组时种子保持不变。所有采样器使用相同的基础种子，每轮迭代前调用 `set_epoch`。示例假定训练代码负责用 DDP 包装模型。

```python
from torch.utils.data import DistributedSampler

seed_everything(42)
model = build_model()
generator = seed_everything(42, rank_offset=True)
sampler = DistributedSampler(dataset, seed=42, shuffle=True)
loader = make_loader(dataset, sampler=sampler, batch_size=4, num_workers=2,
                     generator=generator, worker_init_fn=seed_worker)

for epoch in range(epochs):
    sampler.set_epoch(epoch)
    train_one_epoch(model, loader)
```

## 判断何时停止训练

可以直接调用组件，也可以将它的 `step` 方法绑定到事件，由应用触发。优先级高的回调先执行，同级按注册顺序执行。保存状态时，管理器用注册名区分回调。

```python
from grayai.callbacks import CallbackManager, EarlyStopping

manager = CallbackManager()
manager.add("stop", EarlyStopping(patience=0), event="on_validation_end")
manager.emit("on_validation_end", value=0.25)
saved = manager.state_dict()
assert manager.emit("on_validation_end", value=0.30)["stop"]
manager.load_state_dict(saved)
```

## 管理外部状态

优化器成功更新后，将具名张量传给 ModelEMA 或 SWA。整数缓冲区会直接复制，原始张量仍由应用管理。梯度累积完成后，每次更新只调用一次 clip_grad_norm。若 AMP 已还原梯度，保持 scale 为 1。使用 accumulation_step 时请保持微批次大小一致。

```python
import torch
from grayai.optim import ModelEMA

ema = ModelEMA(decay=0.5)
ema.update({"w": torch.tensor(2.)})
ema.update({"w": torch.tensor(4.)})
assert ema.values["w"].item() == 3.
```

用 save_checkpoint 保存可信的张量和普通数据字典。为 ModelCheckpoint 设置独立目录。

## 对齐数据与预测

使用 IndexedDataset 保留样本 ID。先按组划分数据，再进行采样。BalancedSampler 采用有放回采样。OOFCollector 每次跟踪一轮交叉验证。使用独立数据进行概率校准。向 find_threshold 传入评分函数，得分相同时会选择最小的阈值。

调用 predict_batch 前，先将外部模型设为评估模式。分割任务中，tta 会在求平均前将预测结果还原到原始网格。ModelEnsemble 要求样本和类别顺序一致。合并已保存的预测记录时，用 ensemble 按 ID 对齐。记录会保留分数空间和可选的类别顺序。

## 选择 TTA 模式

将预测函数和批量输入传给 `tta`。分割时，每个视图的预测都会先还原方向再求平均。分类时设置 `classification=True`，直接对分数求平均。

| 模式 | 输入 | 视图 |
| --- | --- | --- |
| `2d`（默认） | `[B, C, H, W]` | 原图、沿宽度翻转、在 H–W 平面旋转 90° |
| `2.5d` | `[B, K, H, W]` 或 `[B, C, K, H, W]` | 对 K 张相邻切片同步应用上述三种变换，保持切片顺序。预测函数可返回中心切片的掩膜。 |
| `3d` | `[B, C, D, H, W]` | 额外沿高度和深度分别翻转，共五个视图。空间输出须保留输入的 D、H、W 尺寸。 |

使用 2.5D 时，先按顺序堆叠相邻切片。下面用简单的张量运算演示输入形状，实际使用时替换为自己的预测函数。

```python
import torch
from grayai.inference import tta

volume = torch.randn(2, 1, 3, 32, 48)
image = volume[:, :, 1]
stack = volume[:, 0]
mask_2d = tta(torch.sigmoid, image, mode="2d", space="probabilities")
mask_25d = tta(lambda x: x.mean(1, keepdim=True), stack, mode="2.5d")
mask_3d = tta(torch.sigmoid, volume, mode="3d", space="probabilities")
```

自定义变换时，传入 `views` 并省略 `mode`。下面的例子只对原图和上下翻转的图像推理。分类时设置 `classification=True`，跳过输出逆变换。

```python
def flip_height(x):
    return x.flip(-2)

mask = tta(torch.sigmoid, image, views=[(flip_height, flip_height)], space="probabilities")
```

## 显示模型参数量

安装 `progress` 扩展后，在训练前调用一次 `show(model)`。每行统计该模块及其子模块的参数。总数包含冻结参数，共享权重只算一次，缓冲区不计入。根日志器上名为 `file` 且接受 INFO 消息的文件处理器也会收到纯文本表格。

```python
from torch import nn
from grayai.callbacks import RichModelSummary

model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
RichModelSummary(max_depth=1).show(model)
```

这个模型共有 8,906 个参数。设为 `max_depth=0` 只看总数，设为 `max_depth=-1` 展开全部子模块。

## 显示训练进度

安装 `progress` 扩展后即可运行下面的示例。示例用两批数值演示输出。训练时，把数据加载器传给 `wrap()`，把计算好的指标传给 `record()`。轮次从 0 开始计数。

```python
from grayai.callbacks import ProgressBar

bar = ProgressBar(objective="loss", monitor="val/dice")
with bar.display(fold=1):
    bar.begin_epoch(epoch=0, total=5, lr=0.001)
    losses = list(bar.wrap([0.3, 0.1], 2, "train"))
    bar.record("train", {"loss": sum(losses) / len(losses)})
    scores = list(bar.wrap([0.85, 0.90], 2, "val"))
    bar.record("val", {"dice": sum(scores) / len(scores)})
    bar.end_epoch(seconds=2.3, best=True)
```

训练和验证结束时，对应的进度条会自动消失。每轮汇总用红色显示损失，绿色显示监控指标。设置 `live=False` 可只保留汇总。退出 `display()` 时会自动关闭进度条。

## 记录 SwanLab 实验

在源码目录运行 `uv pip install ".[swanlab]"`。默认采用离线模式，实验保存在本地。训练和验证共用同一步时，两个指标都会写入，`epoch` 只写一次。

```python
from contextlib import closing
from grayai.callbacks import SwanLabLogger

with closing(SwanLabLogger(project="GrayAI", name="fold1")) as logger:
    logger.log(10, {"epoch": 1, "train/loss": 0.21})
    logger.log(10, {"epoch": 1, "val/dice": 0.91})
```

需要同步到云端时，先登录 SwanLab，再传入 `mode="online"`。也可用 `SwanLabLogger(run=run)` 接入已有实验，由调用方结束该实验。

## 观察运行结果

性能分析器只统计受支持算子的 FLOPs。比较工作负载前，请先检查未计入的算子。测试 CUDA 性能时要指定同步设备。CPU 常驻内存以字节为单位。将已计算的混淆矩阵或选好的错误样本 ID 传给可视化函数，使用后关闭图形。

WandBLogger 复用已有的运行实例。TensorBoardLogger 只关闭自己创建的写入器。请在 finally 语句块中关闭进度条和性能分析回调。
