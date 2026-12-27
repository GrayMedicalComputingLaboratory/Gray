# GrayAI changelog

<!-- towncrier release notes start -->

## 0.14.0

- **Breaking changes** — Import `OOF` from `grayai.evaluation`, seed helpers from `grayai.utils`, and `SaveCheckpoint`, `load_weights` and `resume_training` from `grayai.checkpoint`. Use `ProgressBar` and `print_config` from `grayai.callbacks`. The old imports have been removed.
- Early stopping and checkpoint selection now default to `mode="max"` and require improvement beyond `min_delta`. For loss, set `mode="min"` explicitly. Both accept single-element tensors. Progress displays the supplied epoch number.
- Split logging from terminal displays, defer heavy imports and allow checkpoint components with compatible state methods. Update the bilingual API reference.

## 0.13.2

- Mark configuration trees with 🧾, environment loads with 🌎, model summaries with 🧠, epoch summaries with 📈 and OOF reports with 📊. CSV columns and values stay unchanged.
- Log ⛔️ once when early stopping triggers. Resetting the callback enables the next notification.

## 0.13.1

- Use `SaveCheckpoint(directory="outputs", format="pkl")` to write `best.pkl` and `last.pkl`. Set `save_strategy="all"` to keep each epoch too. Both `.pkl` and `.pt` store the PyTorch state dict with `torch.save` and work with `grayai.utils.load_weights`. The default remains `.pt`.
- Update the bilingual API reference and remove the Hydra badge from the READMEs.

## 0.13.0

- Call `oof(fold, logits, targets, score=score, loss=loss)` after validating each fold's best checkpoint. Save cumulative predictions to `oof.csv` and fold counts, scores, losses, means and population standard deviations to `oof_summary.csv`. Repeating a fold replaces its rows. The batch API remains available.
- **Breaking change** — Replace `from grayai.utils import log_config` with `from grayai.callbacks import load_config`. The short import `from grayai.callback import load_config` also works. The terminal shows the colored CONFIG tree and Hydra file logs receive plain text.
- **Breaking change** — Replace `from grayai.utils import parse_args` with `from grayai.utils import resolve_jupyter_args`. Script and notebook argument handling is unchanged.
- Update the English and Chinese READMEs and API examples.

## 0.12.1

- Show a `CONFIG` tree with one branch per top-level setting in `log_config()`. Nested values use highlighted YAML in input order. INFO logs retain plain text and common credential fields stay masked.

## 0.12.0

- **Breaking change** — Replace `from grayai.inference import tta` with `from grayai.inference import TTA` and call `TTA(...)`. The arguments and prediction behavior are unchanged.
- Load model weights with `grayai.utils.load_weights()` or resume from a training checkpoint with `resume_training()`. Pass the optimizer, scheduler, AMP scaler, EMA, SWA and checkpoint tracker to restore their saved states.
- Inspect runtime versions and hardware with `get_environment_info()` and write experiment metadata to `metadata.json` with `save_metadata()`.
- Normalize images and volumes with `grayai.dicom.normalize_intensity()` using z-score, min-max or percentile scaling.
- Refresh the README and bilingual API reference with updated examples.

## 0.11.0

- Add `from grayai.callback import progress_bar` as a short import for `ProgressBar`. Existing imports from `grayai.callbacks` and `grayai.callbacks.logging` continue to work.
- **Migration** — Consolidate progress bars, model summaries and file reporting in `grayai.callbacks.logging`. Replace direct imports from the removed `grayai.callbacks.progress_bar` and `grayai.callbacks.rich_model_summary` modules with `from grayai.callbacks import ProgressBar, RichModelSummary`.
- Update bilingual documentation, examples and source links.

## 0.10.0

- **Breaking change** — Replace `oof()` and `oof_summary()` with `grayai.inference.OOF`. Keep validation score-only and pass held-out predictions from each fold's best model to `update()`. `compute()` returns CPU tensors in update order. Pass sample IDs to align predictions with the original rows. Use `summary=True` for counts and `save()` for CSV export.
- Save source files and configuration with `snapshot()`. Repeated calls create numbered directories. Review copied files for embedded secrets before sharing.
- Display JSON, YAML, configuration directories, mappings and argparse namespaces with `log_config()`. Rich and PyYAML are now base dependencies.
- Use `parse_args()` in scripts and Jupyter without passing kernel arguments to argparse.
- Import `ProgressBar` and `RichModelSummary` from `grayai.callbacks.logging` or their existing locations.
- Update the English and Chinese API reference, examples and README.

## 0.9.0

- **Breaking change** — Rename the `SaveCheckpoint` keyword and attribute from `strategy` to `save_strategy`. Use `SaveCheckpoint(directory, save_strategy="all")` for per-epoch snapshots. The default `"best_last"` still keeps only the best and latest checkpoints.
- Add `grayai.inference.oof` to generate out-of-fold predictions in the original sample order. Set `summary=True` to display training and validation counts before fitting, or call `oof_summary(folds)` separately.
- Update the bilingual API reference, examples and README for both changes.

## 0.8.0

- **Breaking change** — Remove `grayai.callbacks.Profiler`. Manage profiling directly in the training loop.
- Add eight DICOM utilities for windowing, HU conversion, resampling, NIfTI export, spacing, grayscale display, slicing and partial metadata redaction. Review pixels and remaining metadata before sharing.
- Add five WSI utilities for thumbnails, physical resolution, patch coordinates, streaming patch extraction and CLAM-style attention heatmaps. Overlapping scores are averaged. Gaussian smoothing is enabled by default and can be disabled with `blur=False`.
- Install both optional imaging modules with `pip install "grayai[dicom,wsi]"`, or select just one extra. The base installation stays lightweight.
- Update the bilingual API reference with runnable examples, parameter descriptions and source links.

## 0.7.0

- **Breaking change** — Replace `ModelCheckpoint` and `OnExceptionCheckpoint` with `SaveCheckpoint`. Call `save(model, epoch=epoch, score=score)` after validation. The default maximizes the score and keeps `best.pt` and `last.pt`. Use `mode="min"` for loss or `strategy="all"` to also keep each epoch. Handle exception saves in your training loop.
- Add independent `EMA` and `SWA` callbacks. Update EMA after successful optimizer steps and SWA at epoch boundaries. Call `finalize()` to get an inference model.
- Use `format="ckpt"` to save training state, including optional EMA and SWA state, or `format="torchscript"` to export a scriptable model.
- Update the bilingual API reference with runnable examples, syntax highlighting and links to source code. Add the Gray logo and development status to the documentation and README.

## 0.6.0

- **Breaking change** — `grayai.utils` now exports only `activate_env`. The previous `Stopwatch`, `format_bytes`, `get_logger`, `optional`, `system_info` and `version_at_least` exports have been removed.
- Call `activate_env()` to load a local `.env` into the current process. Use `keys` to select names and `override=True` to replace existing values. Logs show counts and the filename without printing variable values.
- Add `python-dotenv` as a runtime dependency and update the bilingual API reference and examples.

## 0.5.0

- **Breaking change** — The package now exposes 25 entries across `callbacks`, `inference` and `utils`. The data, evaluation, I/O, losses, optimization, profiling and visualization modules have been removed.
- Import `seed_worker` from `grayai.callbacks`. The top-level `seed_everything` import still works.
- Supply a `writer(path, state, step=...)` function for both checkpoint policies. Use `Profiler` to manage a profiling window.
- Use `system_info()` for software versions and `blend()` for aligned prediction tensors. Use `tta()` for 2D, 2.5D and 3D inputs.
- Update the bilingual API reference, installation guide and examples to match the smaller package.

## 0.4.1

- Document inputs, return values, yielded items and in-place changes in the public Python API and bilingual reference.
- Match Rich model summary table borders between the Windows console and the job log.

## 0.4.0

- **Breaking change** — Replace imports and calls of `spatial_tta` with `tta`. Existing positional custom views still work. Choose a spatial mode or pass custom views.
- Seed Python, PyTorch and installed NumPy with `from grayai import seed_everything`. Pass `numpy=False` to leave NumPy untouched. Opt into global rank offsets after process group initialization.
- Inspect the runtime with `system_info(detailed=True)`, choose a CUDA, XPU, MPS or CPU device with `resolve_device` and clear unused caches with `release_memory`.
- Add `RichModelSummary`, `AverageMeter`, `freeze` and `unfreeze` for model inspection and training logs.
- Load matching weights with `load_pretrained`. Use `training_state` and `resume_training` to save and restore optimizer, scheduler, AMP scaler and random states alongside the model.
- Update the English and Chinese guides, API parameter descriptions and GitHub source links.

## 0.3.0

- **Breaking change** — Remove `grayai.registry`. Replace registry lookups with direct imports or an application-owned mapping before upgrading.
- Document parameter types, defaults, required arguments and tensor shapes in Chinese and English. Each API entry and method links to its definition on GitHub.
- Add integration tests for EMA and SWA updates, gradient and learning rate monitoring, out-of-fold predictions, summary statistics and confidence intervals.

## 0.2.0

- Add 2D, 2.5D and 3D test-time augmentation to `spatial_tta`. Slice stacks retain their order and volumetric predictions are aligned before averaging.
- Show training and validation progress with Rich and keep a single summary per epoch.
- Add the optional `swanlab` extra and `SwanLabLogger` with offline logging by default.
- Open the bilingual API reference in dark mode by default and remember the selected theme.
- Consolidate the repository around `src/grayai` and the three standalone PyTorch examples.

## 0.1.0

GrayAI's first release includes 11 independent PyTorch modules with 121 public API entries.
It supports callback dispatch, optimization, losses, sampling, inference, evaluation,
profiling, visualization, file I/O, registration and general utilities.

The bilingual API reference includes searchable signatures and component recipes.
Python 3.10+ and PyTorch 2.6+ are required.
