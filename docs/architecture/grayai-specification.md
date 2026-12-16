# GrayAI architecture

Applications own the model and training loop. GrayAI exposes three modules.

| Module | Responsibilities | Internal imports |
| --- | --- | --- |
| `callbacks` | Seeding, logging, early stopping, checkpoint selection and timing | `utils` |
| `inference` | Batched prediction, test-time augmentation and tensor ensembles | None |
| `utils` | Software versions, optional imports, formatting, logging and timing | None |

Importing `grayai` reads package metadata. Accessing `grayai.seed_everything` loads the function from `grayai.callbacks`. Optional logging providers load on demand.

Checkpoint policies call a supplied writer. The application chooses what to save and how to serialize it. Inference functions accept a callable and tensors. Callers prepare the model for evaluation and align predictions before blending.

The API reference uses each module's `__all__` and source signatures. Parameter descriptions and output translations live in `docs_theme`. English output descriptions come from the Python docstrings.
