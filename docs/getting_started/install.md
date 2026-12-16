# Install GrayAI

Use Python 3.10+ and install a PyTorch 2.6+ build appropriate for your platform. From this checkout run the following command.

```bash
uv pip install .
```

After publication the equivalent command is `pip install grayai`.

| Extra | Feature |
| --- | --- |
| vision, numpy | Image codecs and array conversion |
| yaml, cache | Configuration and locked downloads |
| evaluation | Grouped stratification, calibration and statistical intervals |
| profiling | Process RSS |
| visualization, graph | Matplotlib figures and Graphviz graphs |
| progress, tensorboard, wandb | Optional logging interfaces |

Use `uv pip install ".[vision,visualization]"` for selected features or `uv pip install ".[all]"` for the full set. Rendering Graphviz to a file also requires the Graphviz system executable.

## Verify installation

This example tolerates one missed improvement. The second consecutive miss makes `step` return `True`.

```python
from grayai.callbacks import EarlyStopping

stop = EarlyStopping(patience=1, mode="min")
assert [stop.step(x) for x in (2., 3., 4.)] == [False, False, True]
```

The previous Gray CLI and its templates are available in the legacy repository history at v0.5.1. They are outside the GrayAI distribution.
