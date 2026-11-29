# Gray CV project

项目代码和配置都放在 `source` 目录。

- `data/dataset.py`：项目 Dataset 基类自动读取当前 fold 的 CSV 行；在 `__getitem__` 中实现图像和标签读取。
- `data/data_utils.py`：解析单个 fold assignment CSV、按 fold 列构建 DataLoader，并在训练前检测 train/valid ID 泄露。
- `gen_folds.py`：按 `data.folds` 生成单个分组 K 折 CSV，默认 5 折；每行新增从 1 开始的 `fold` 列。支持 `groupkfold` 和需配置标签列的 `stratified_groupkfold`。
- `model/model.py`：实现项目模型和任务专属 `forward_model`。
- `transform/transforms.py`：修改图像预处理和增强 transforms。
- `validation/oof.py`：校验、保存 OOF 分数；通过 `oof.plot` 和 `oof.html` 控制评估图和 Gallery。
- `utils/plot.py`：混淆矩阵、ROC、PR、校准、置信度、fold 对比、分类别指标和交互式错误样本 Gallery。
- `utils/callback.py`：统一提供 `early_stop`、`save_checkpoint`、`SWA` 和 `EMA`。
- `engine/engine.py`：固定提供 `train_one_epoch`、`valid_one_epoch`。
- `loss/loss.py`、`metric/metric.py`：由 `gray init --task` 生成对应任务的实现；`metric` 配置支持大小写不敏感的单个名称或名称列表，指标优先使用 TorchMetrics。
- `utils/font.py`：终端颜色和加粗文字格式。
- `local_infer.py`：可导入项目代码的本地推理，入口函数为 `main()`。
- `server_infer.py`：不依赖项目模块的独立推理，入口函数为 `main()`。

先按配置生成 folds，再训练全部折：

`python gen_folds.py --config config/base.yaml`

`python train.py --config config/base.yaml`

黑底 Gallery example 位于 `examples/error_gallery_example.html`。OOF 样本记录需包含 `sample_id`、`fold`、`y_true`、`probabilities`，可选 `image_path`。

单独训练第 1 折并选择第 1 张 GPU：

`python train.py --config config/base.yaml --fold 1 --device 1`

`--devide` 是 `--device` 的兼容拼写。每折 checkpoint 和 manifest 独立保存，训练结束会记录各折指标均值和标准差。每次运行会创建 `output_dir/<experiment.name>_<时间戳>/`，并将本次 `config.yaml` 复制到该目录；checkpoint 位于其 `train/fold_x/` 下。推理会从基础配置的实验名前缀自动定位最近一次运行。

fold CSV 由 `data.splitter` 选择 `groupkfold` 或 `sgkf`（需要设置 `data.stratify_column`）；训练、推理的 `--fold` 均从 1 开始。

推理参数只描述模型和输入预处理，不选择任务：

`python local_infer.py --config config/base.yaml --fold 1`

`python export_model.py --config config/base.yaml --fold 1`

`python server_infer.py --model model.pt --input image.png --image-size 224 --channels 3`

`training.auto_oof: true` 会在全部 fold 训练完成后加载各折最佳权重并自动生成 `validation/oof.npy`，同时保存 targets 与 fold 索引；仅训练单折时不允许开启。检测预测以 `[sample_index, class_id, score, x1, y1, x2, y2]` 数值行保存。`training.save_policy` 支持 `best`、`every`、`best_and_final`；Early stopping、SWA 与 EMA 默认关闭，可在 `training.early_stopping`、`training.swa`、`training.ema` 中开启。SWA 与 EMA 不能同时开启；SWA 的 `start_epoch` 使用从 1 开始的 epoch 编号，EMA 可通过 `training.ema.decay` 设置衰减率。配置文件中的选项注释放在对应参数行末。

