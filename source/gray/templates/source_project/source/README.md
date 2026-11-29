# Gray CV project

项目代码和配置都放在 `source` 目录。

- `data/dataset.py`：实现项目自己的 Dataset 类和 `build_dataset`。
- `model/model.py`：实现项目模型和任务专属 `forward_model`。
- `transform/transforms.py`：修改图像预处理和增强 transforms。
- `engine/engine.py`：固定提供 `train_one_epoch`、`valid_one_epoch`。
- `loss/loss.py`、`metric/metric.py`：由 `gray init --task` 生成对应任务的实现，优先复用 PyTorch、scikit-learn、MONAI 和 TorchMetrics。
- `utils/font.py`：终端颜色和加粗文字格式。
- `local_infer.py`：可导入项目代码的本地推理，入口函数为 `main()`。
- `server_infer.py`：不依赖项目模块的独立推理，入口函数为 `main()`。

训练命令：

`python train.py --config config/base.yaml`

推理参数只描述模型和输入预处理，不选择任务：

`python server_infer.py --model model.pt --input image.png --image-size 224 --channels 3`

`training.save_policy` 支持 `best`、`every`、`best_and_final`。配置文件中的选项注释放在对应参数行末。

