import pytest
import torch

from grayai import inference as i
from grayai.checkpoint import SaveCheckpoint

x = torch.ones(2)


@pytest.mark.parametrize(
    "operation",
    [
        lambda: SaveCheckpoint(".", save_strategy="keep"),
        lambda: SaveCheckpoint(".", format="unknown"),
        lambda: SaveCheckpoint(".", mode="up"),
        lambda: SaveCheckpoint(".").save(torch.nn.Identity(), epoch=1, score=float("nan")),
        lambda: SaveCheckpoint(".").load_state_dict(
            {"mode": "min", "best_score": 0.2, "best_epoch": 0}
        ),
        lambda: i.ModelEnsemble([]),
        lambda: i.blend([], space="logits"),
        lambda: i.blend([x, x.double()], space="logits"),
        lambda: i.blend([-x], space="probabilities"),
        lambda: i.vote(x),
        lambda: i.predict_batch(lambda t: t[:1], x),
    ],
)
def test_bad_inputs(operation):
    with pytest.raises(ValueError):
        operation()


def test_batch_predictions():
    assert len(list(i.predict_batches(lambda a: a, [x, x]))) == 2
    assert i.TTA(
        lambda a: a.flatten(1).sum(1), torch.ones(2, 2, 2), classification=True
    ).tolist() == [4.0, 4.0]
