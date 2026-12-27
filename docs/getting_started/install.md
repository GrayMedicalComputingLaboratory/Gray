# Install GrayAI

```bash
pip install grayai
```

## When to call each method

| Method | When to call it | Effect |
| --- | --- | --- |
| `ema.step()` | After each successful optimizer update | Update the exponential average. |
| `swa.step(epoch)` | After the last optimizer update of each epoch | Update the average and SWALR from `start_epoch`. |
| `bar.record(stage, scores)` | After training or validation | Collect values for `bar.end_epoch()`. Other stages print immediately. |
| `saver.save(model, epoch=epoch, score=score)` | After validation, before breaking the loop | Write the latest checkpoint and update the best on improvement. |
| `stop.step(score)` | Once per validation | Return whether to stop. Patience counts validation checks. |
| `oof.update(fold, preds, targets)` | Per validation batch | Append CPU copies in memory. Use `oof.save(path)` to export predictions. |
| `oof(fold, logits, targets, score=score, loss=loss)` | Once per fold after reloading the best model | Replace that fold and write both CSV files. |

Use the same `mode` and `min_delta` for `EarlyStopping` and `SaveCheckpoint`. Both default to `mode="max"` and `min_delta=0.0`. **If you monitored loss with the previous early stopping default, set `mode="min"` explicitly.** Both accept a finite number or a single-element tensor. Ties and changes exactly equal to the threshold do not count. When restoring older checkpoints, use `min_delta=0.0`.

Pass the same epoch to the display, SWA and checkpoint. The display no longer adds one. Use `range(1, epochs + 1)` to start at 1. Passing 0 displays 00 and stores 0. Resuming returns the saved epoch plus one.

Import `ProgressBar` and `print_config` from `grayai.callbacks`. `print_config` displays a configuration tree and returns `None`.
