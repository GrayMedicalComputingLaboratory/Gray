# GrayAI

GrayAI is a PyTorch training and inference framework developed by **GrayMedicalImagingLabtory**. The framework is under active development.

Use [callbacks](api/callbacks.md) for EMA and SWA weight averaging, checkpoints, training logs, seeding and early stopping. Use [inference](api/inference.md) for prediction and test-time augmentation. [Utilities](api/utils.md) load environment variables from a local .env file.

Use [dicom](api/dicom.md) for CT calibration, resampling and NIfTI export. Use [wsi](api/wsi.md) to extract patches and visualize attention with CLAM-style heatmaps. Install the corresponding optional dependencies from the checkout with `pip install ".[dicom,wsi]"`.

[Installation](getting_started/install.md)
