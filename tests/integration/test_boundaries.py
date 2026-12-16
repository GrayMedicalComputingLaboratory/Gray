import pytest
import torch

from grayai import callbacks as c
from grayai import inference as i
from grayai import utils as u

x = torch.ones(2)


@pytest.mark.parametrize(
    "operation",
    [
        lambda: c.ModelCheckpoint(".", k=0, writer=print),
        lambda: c.ModelCheckpoint(".", writer=print).step(float("nan"), 1, dict),
        lambda: c.ModelCheckpoint(".", writer=print).load_state_dict(
            {"mode": "max", "k": 1, "kept": {}}
        ),
        lambda: i.ModelEnsemble([]),
        lambda: i.blend([], space="logits"),
        lambda: i.blend([x, x.double()], space="logits"),
        lambda: i.blend([-x], space="probabilities"),
        lambda: i.vote(x),
        lambda: i.predict_batch(lambda t: t[:1], x),
        lambda: u.format_bytes(-1),
    ],
)
def test_bad_inputs(operation):
    with pytest.raises(ValueError):
        operation()


def test_batch_predictions():
    assert len(list(i.predict_batches(lambda a: a, [x, x]))) == 2
    assert i.tta(
        lambda a: a.flatten(1).sum(1), torch.ones(2, 2, 2), classification=True
    ).tolist() == [4.0, 4.0]
