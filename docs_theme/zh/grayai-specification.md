# GrayAI 架构

模型和训练循环由应用管理。GrayAI 提供三个独立模块。

| 模块 | 职责 |
| --- | --- |
| `callbacks` | 设置随机种子、用 EMA 和 SWA 平均权重、记录日志、判断早停、筛选检查点和计时 |
| `inference` | 批量预测、测试时增强和张量融合 |
| `utils` | 从本地 `.env` 加载指定的环境变量 |

导入 `grayai` 时只读取包的元数据。访问 `grayai.seed_everything` 时才会从 `grayai.callbacks` 加载该函数。可选日志依赖也会按需加载。

SaveCheckpoint 通过 strategy 指定保留哪些文件，通过 format 指定保存格式。推理函数接收可调用对象和张量，请先将模型切换为评估模式，并在融合前对齐各组预测。

API 文档依据各模块的 `__all__` 和源码签名生成。双语参数说明和返回值翻译位于 `docs_theme`，英文返回值说明来自 Python 文档字符串。
