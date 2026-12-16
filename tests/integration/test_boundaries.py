import pytest
import torch

from grayai import callbacks as c
from grayai import data as d
from grayai import evaluation as e
from grayai import inference as i
from grayai import io
from grayai import losses as l
from grayai import optim as o
from grayai import profiling as p
from grayai import utils as u

x = torch.ones(2)


@pytest.mark.parametrize(
    "operation",
    [
        lambda: c.ModelCheckpoint(".", k=0),
        lambda: c.ModelCheckpoint(".").step(float("nan"), 1, dict),
        lambda: c.ModelCheckpoint(".").load_state_dict({"mode": "max", "k": 1, "kept": {}}),
        lambda: c.SWACallback(start=-1),
        lambda: c.SWACallback().step({}, -1),
        lambda: c.BatchSizeFinder().find(lambda n: True, low=0),
        lambda: c.GradientAccumulationScheduler({1: 2}),
        lambda: c.CallbackManager().emit("invalid"),
        lambda: c.CallbackManager().add("abc", object(), event="on_update"),
        lambda: d.stratified_split([], fraction=1),
        lambda: d.stratified_split([1, 2]),
        lambda: d.BalancedSampler([]),
        lambda: d.tensor_stats(torch.tensor([])),
        lambda: d.IndexedDataset([], ["foo"]),
        lambda: d.split_indices(0),
        lambda: d.hard_negatives(x, x, 1),
        lambda: d.hard_negatives(x, x.bool(), 3),
        lambda: e.find_threshold(x, [], lambda _: 1),
        lambda: e.compare_experiments({}, {"a": 2}),
        lambda: e.error_cases({}, {"a": 2}),
        lambda: e.summarize([]),
        lambda: e.confidence_interval([1.0]),
        lambda: i.predictions(["a"], x, space="values"),
        lambda: i.predictions(["a", "b"], x, space="unknown"),
        lambda: i.predictions(["a", "b"], x, space="logits", classes=["a"]),
        lambda: i.ModelEnsemble([]),
        lambda: i.ensemble([]),
        lambda: i.blend([], space="logits"),
        lambda: i.blend([x, x.double()], space="logits"),
        lambda: i.blend([-x], space="probabilities"),
        lambda: i.vote(x),
        lambda: i.predict_batch(lambda t: t[:1], x),
        lambda: l.reduce_loss(x, weight=-x),
        lambda: l.reduce_loss(x, reduction="bad"),
        lambda: l.focal_loss(x, x, gamma=-1),
        lambda: l.dice_loss(x, x),
        lambda: l.giou_loss(x, x),
        lambda: l.contrastive_loss(x, x),
        lambda: l.triplet_loss(x, x, x, margin=-1),
        lambda: l.combine_losses({}, {}),
        lambda: l.MultiTaskLoss(0),
        lambda: l.MultiTaskLoss(3)(x),
        lambda: o.accumulation_step(0, 0, 1),
        lambda: o.warmup_factor(-1, 4),
        lambda: o.clip_grad_norm([x], 1, scale=0),
        lambda: o.clip_grad_norm([x, x], 1),
        lambda: o.clip_gradients_([x], 0),
        lambda: u.format_bytes(-1),
        lambda: u.require_tensor(x, ndim=2),
        lambda: u.resolve_device(9999),
        lambda: io.load_config("bad.ext"),
        lambda: io.save_config("bad.ext", {}),
        lambda: p.get_model_flops(torch.nn.Linear(2, 1), x),
    ],
)
def test_bad_inputs(operation):
    with pytest.raises(ValueError):
        operation()


def test_lifecycle():
    m = c.CallbackManager()
    m.add("empty", c.Callback())
    m.add("monitor", c.TerminateOnNaN(), event="on_end")
    for event in (
        "on_start",
        "on_batch_end",
        "on_update",
        "on_validation_end",
        "on_epoch_end",
        "on_exception",
        "on_end",
    ):
        assert m.emit(event, value=1.0)["empty"] is None

    def trial(n):
        if n > 5:
            raise torch.cuda.OutOfMemoryError()
        return True

    assert c.BatchSizeFinder().find(trial)[0] == 5
    assert u.require_tensor(x, ndim=1) is x
    assert len(list(i.predict_batches(lambda a: a, [x, x]))) == 2
    assert i.spatial_tta(
        lambda a: a.flatten(1).sum(1), torch.ones(2, 2, 2), classification=True
    ).tolist() == [4.0, 4.0]
    assert o.clip_grad_norm([x], 1) == 0


def test_stratified_groups():
    pytest.importorskip("sklearn")
    folds = d.split_indices(8, labels=[0, 1] * 4, groups=[0, 0, 1, 1, 2, 2, 3, 3])
    assert len(folds) == 2
    assert u.tensor_to_numpy(x).tolist() == [1.0, 1.0]
