# 安装 GrayAI

```bash
pip install grayai
```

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
