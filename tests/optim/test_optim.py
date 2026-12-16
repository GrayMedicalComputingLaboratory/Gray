import pytest
import torch

import grayai.optim as o


def test_groups():
    a, b = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(2))
    groups = o.parameter_groups(
        [("a", a), ("b", b)], lr=0.1, layer_ids={"a": 0, "b": 1}, decay=0.5, no_decay=["b"]
    )
    assert [g["lr"] for g in groups] == [0.05, 0.1]
    with pytest.raises(ValueError):
        o.parameter_groups([("a", a), ("b", a)], lr=0.1)
    opt = o.create_optimizer("adamw", groups)
    scheduler = o.create_scheduler("step", opt, step_size=1)
    a.grad = torch.tensor([6.0, 8.0])
    assert o.clip_grad_norm([a], 1, scale=2) == 5
    assert o.gradient_norms([("a", a)])["a"] == pytest.approx(1)
    opt.step()
    scheduler.step()
    o.move_optimizer_state_(opt, "cpu")
    assert opt.param_groups[0]["lr"] == pytest.approx(0.005)
    assert o.accumulation_step(4, 5, 2) == (1.0, True)
    assert o.warmup_factor(2, 4) == 0.5


@pytest.mark.parametrize("avg,expected", [(o.ModelEMA(0.8), 1.4), (o.SWA(), 2.0)])
def test_average(avg, expected):
    for x in [1.0, 3.0]:
        avg.update({"x": torch.tensor(x, requires_grad=True), "n": torch.tensor(int(x))})
    assert avg.values["x"].item() == pytest.approx(expected)
    assert not avg.values["x"].requires_grad and avg.values["n"] == 3
    with pytest.raises(ValueError):
        avg.update({"z": torch.ones(1)})
