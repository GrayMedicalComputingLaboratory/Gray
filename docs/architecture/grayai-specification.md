# GrayAI architecture

Applications own the model and training loop. GrayAI exposes three modules.

| Module | Responsibilities | Internal imports |
| --- | --- | --- |
| `callbacks` | Seeding, EMA and SWA weight averaging, logging, early stopping, checkpoint selection and timing | None |
| `inference` | Batched prediction, test-time augmentation and tensor ensembles | None |
| `utils` | Load selected environment variables from a local `.env` file | None |

Importing `grayai` reads package metadata. Accessing `grayai.seed_everything` loads the function from `grayai.callbacks`. Optional logging providers load on demand.

SaveCheckpoint separates file retention (strategy) from serialization (format). Inference functions accept a callable and tensors. Callers prepare the model for evaluation and align predictions before blending.

The API reference uses each module's `__all__` and source signatures. Parameter descriptions and output translations live in `docs_theme`. English output descriptions come from the Python docstrings.
