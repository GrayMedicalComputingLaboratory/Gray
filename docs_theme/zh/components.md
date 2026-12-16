# 组件示例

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

调用 predict_batch 前，先将外部模型设为评估模式。分割任务中，spatial_tta 会在求平均前将预测结果还原到原始网格。ModelEnsemble 要求样本和类别顺序一致。合并已保存的预测记录时，用 ensemble 按 ID 对齐。记录会保留分数空间和可选的类别顺序。

## 观察运行结果

性能分析器只统计受支持算子的 FLOPs。比较工作负载前，请先检查未计入的算子。测试 CUDA 性能时要指定同步设备。CPU 常驻内存以字节为单位。将已计算的混淆矩阵或选好的错误样本 ID 传给可视化函数，使用后关闭图形。

WandBLogger 复用已有的运行实例。TensorBoardLogger 只关闭自己创建的写入器。请在 finally 语句块中关闭进度条和性能分析回调。

Registry 仅加载明确允许的入口点。无需发现插件时可直接注册构造函数。
