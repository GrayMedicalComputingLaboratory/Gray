# GrayAI

Independent Components, Unified Ecosystem.

GrayAI provides modular engineering utilities for PyTorch. Your application owns the model, scores and control flow. Requires Python 3.10+ and PyTorch 2.6+.

```bash
python -m pip install grayai
```

```python
from grayai.callbacks import EarlyStopping

stop = EarlyStopping(patience=1)
assert [stop.step(x) for x in [0.5, 0.6, 0.7]] == [False, False, True]
```

Read the [bilingual API reference](https://graymedicalcomputinglaboratory.github.io/Gray/) or see the [source and guides](https://github.com/GrayMedicalComputingLaboratory/Gray/tree/main/docs) for optional dependencies. The legacy Gray CLI is separate.
