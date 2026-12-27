# GrayAI

GrayAI is a PyTorch training and inference framework developed by **GrayMedicalImagingLabtory**. The framework is under active development.

Use [callbacks](api/callbacks.md) for EMA, SWA, early stopping and training logs. Use [checkpoint](api/checkpoint.md) to save and restore models, [inference](api/inference.md) for prediction and TTA, and [evaluation](api/evaluation.md) for out-of-fold predictions. [Utilities](api/utils.md) manage seeds, environment variables and snapshots.

Use [dicom](api/dicom.md) for CT calibration, resampling and NIfTI export. Use [wsi](api/wsi.md) to extract patches and visualize attention with CLAM-style heatmaps. Install the corresponding optional dependencies with `pip install "grayai[dicom,wsi]"`.

[Installation](getting_started/install.md)
