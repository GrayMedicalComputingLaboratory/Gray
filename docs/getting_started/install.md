# Install GrayAI

GrayAI provides training logs, seeding, early stopping and inference tools for PyTorch. It requires Python 3.10+ and PyTorch 2.6+.

Run this from the repository root to install the checkout with Rich progress bars.

```bash
python -m pip install -e ".[progress]"
```

Choose any of `numpy`, `progress`, `swanlab`, `tensorboard` and `wandb`, or install `all` for every extra.

| Extra | Purpose |
| --- | --- |
| numpy | Seed the global NumPy generator |
| progress | Show Rich progress bars and model summaries |
| swanlab | Start a SwanLab run in offline mode by default |
| tensorboard | Create a SummaryWriter |
| wandb | Supply your own W&B run |

```python
from grayai.utils import system_info

print(system_info())
```
