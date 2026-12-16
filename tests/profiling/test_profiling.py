import pytest
import torch

import grayai.profiling as p


def test_measure():
    layer = torch.nn.Linear(3, 2, bias=False).eval()
    x = torch.ones(4, 3)
    assert p.model_summary(layer)["parameters"] == 6
    assert p.get_model_flops(layer, x) == 48
    assert p.profile(lambda: layer(x))["macs"] == 24
    calls = []
    report = p.benchmark(lambda: calls.append(1), warmup=2, repeats=3)
    assert len(calls) == 5 and report["samples_per_second"] > 0
    with pytest.raises(ValueError):
        p.benchmark(lambda: None, repeats=0)
