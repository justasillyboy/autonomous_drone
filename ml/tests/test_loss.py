"""Optional training-dependency tests; run with pinned Ultralytics installed."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from uav_ml import loss  # noqa: E402


def _masks():
    target = torch.zeros(1, 8, 8)
    target[:, 2:6, 2:6] = 1
    boxes = torch.tensor([[1.0, 1.0, 7.0, 7.0]])
    area = torch.tensor([36 / 64])
    return target, boxes, area


@pytest.mark.parametrize("magnitude", [20.0, 80.0, 1000.0])
def test_auxiliary_loss_is_stable_and_prefers_correct_extreme_logits(magnitude):
    target, boxes, area = _masks()
    correct = ((target * 2 - 1) * magnitude).requires_grad_()
    good, _ = loss.mask_auxiliary_loss(correct, target, boxes, area, 0.04, 0.03)
    wrong, _ = loss.mask_auxiliary_loss(-correct, target, boxes, area, 0.04, 0.03)
    assert torch.isfinite(good) and good < 1e-5 and wrong > good + 0.1
    wrong.backward()
    assert torch.isfinite(correct.grad).all() and correct.grad.abs().sum() > 0


def test_auxiliary_loss_ignores_logits_outside_the_matched_box():
    target, boxes, area = _masks()
    a = torch.zeros_like(target)
    b = a.clone()
    b[:, 0, :] = 100
    b[:, 7, :] = -100
    b[:, :, 0] = 100
    b[:, :, 7] = -100
    first, _ = loss.mask_auxiliary_loss(a, target, boxes, area, 0.04, 0.03)
    second, _ = loss.mask_auxiliary_loss(b, target, boxes, area, 0.04, 0.03)
    torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("weights", [(0.04, 0.0), (0.0, 0.03), (0.04, 0.03)])
def test_half_precision_reductions_do_not_overflow_or_poison_disabled_terms(weights):
    logits = torch.full((1, 128, 128), 80.0, dtype=torch.float16, requires_grad=True)
    target = torch.zeros_like(logits)
    boxes, area = torch.tensor([[0.0, 0.0, 128.0, 128.0]]), torch.ones(1)
    objective, _ = loss.mask_auxiliary_loss(logits, target, boxes, area, *weights)
    assert torch.isfinite(objective)
    objective.backward()
    assert torch.isfinite(logits.grad).all()


def test_mask_objective_backpropagates_to_coefficients_and_prototypes():
    target, boxes, area = _masks()
    coefficients = torch.tensor([[0.1, 0.2]], requires_grad=True)
    prototypes = torch.stack([torch.ones(8, 8), target[0]]).requires_grad_()
    logits = torch.einsum("in,nhw->ihw", coefficients, prototypes)
    objective, stats = loss.mask_auxiliary_loss(logits, target, boxes, area, 0.04, 0.03)
    objective.backward()
    for grad in (coefficients.grad, prototypes.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert set(stats) == {"boundary", "dice"}
    assert all(not v.requires_grad for v in stats.values())


@pytest.fixture(scope="module")
def segmentation_model():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    torch.set_num_threads(2)
    model = YOLO("yolo11n-seg.yaml").model
    model.args = get_cfg()
    return model


def _native_inputs():
    target, boxes, area = _masks()
    coefficients = torch.tensor([[0.1, 0.2]], requires_grad=True)
    prototypes = torch.stack([torch.ones(8, 8), target[0]]).requires_grad_()
    return target, coefficients, prototypes, boxes, area


def test_zero_weights_preserve_the_native_mask_loss_exactly(segmentation_model):
    from ultralytics.utils.loss import v8SegmentationLoss

    args = _native_inputs()
    criterion = loss.BoundaryDiceSegmentationLoss(segmentation_model, 0.0, 0.0)
    actual = criterion.single_mask_loss(*args)
    native = v8SegmentationLoss.single_mask_loss(*args)
    torch.testing.assert_close(actual, native, rtol=0, atol=0)


def test_callback_records_that_auxiliary_mask_loss_really_ran(segmentation_model, tmp_path):
    callbacks = {}
    yolo = SimpleNamespace(add_callback=lambda event, fn: callbacks.update({event: fn}))
    loss.register_auxiliary_loss(yolo, 0.04, 0.03)
    trainer = SimpleNamespace(model=segmentation_model, save_dir=tmp_path)
    callbacks["on_train_start"](trainer)
    actual = trainer.model.criterion.single_mask_loss(*_native_inputs())
    assert torch.isfinite(actual)
    callbacks["on_train_end"](trainer)
    record = json.loads((tmp_path / "auxiliary_loss.json").read_text())
    assert record["applied_calls"] == 1
    assert record["weights"] == {"boundary": 0.04, "dice": 0.03}
    assert record["mean_components"]["boundary"] > 0
    del trainer.model.criterion


def test_requested_auxiliary_loss_cannot_silently_finish_without_application(
    segmentation_model, tmp_path
):
    callbacks = {}
    yolo = SimpleNamespace(add_callback=lambda event, fn: callbacks.update({event: fn}))
    loss.register_auxiliary_loss(yolo, 0.04, 0.03)
    trainer = SimpleNamespace(model=segmentation_model, save_dir=tmp_path)
    callbacks["on_train_start"](trainer)
    with pytest.raises(RuntimeError, match="never applied"):
        callbacks["on_train_end"](trainer)
    del trainer.model.criterion


def test_unsupported_criterion_fails_before_training(tmp_path):
    callbacks = {}
    yolo = SimpleNamespace(add_callback=lambda event, fn: callbacks.update({event: fn}))
    loss.register_auxiliary_loss(yolo, 0.04, 0.03)
    trainer = SimpleNamespace(
        model=SimpleNamespace(init_criterion=lambda: object()), save_dir=tmp_path
    )
    with pytest.raises(TypeError, match="criterion"):
        callbacks["on_train_start"](trainer)
