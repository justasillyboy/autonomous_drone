"""Optional E2 objectives on matched instance masks, not unmatched raw prototypes.

Tested with Ultralytics 8.4.187. Import only when training with auxiliary loss: torch and
Ultralytics are deliberately not dependencies of the lightweight ML evaluation package.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask


def mask_auxiliary_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    boxes: torch.Tensor,
    area: torch.Tensor,
    boundary_weight: float,
    dice_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Cropped edge BCE and per-instance soft Dice, summed over matched anchors.

    Shapes: logits/target N,H,W; boxes N,4 in prototype pixels; area N as image fractions.
    The caller applies Ultralytics' foreground-anchor normalisation to the combined loss.
    Component statistics are detached; the returned objective keeps the full gradient.
    """
    # AMP can produce fp16 logits. Even moderate masks can overflow a half-precision
    # reduction; inf * 0 would also poison an auxiliary term whose weight is zero.
    logits = logits.float()
    zero = logits.sum() * 0
    if logits.shape[0] == 0 or (boundary_weight == 0 and dice_weight == 0):
        return zero, {"boundary": zero.detach(), "dice": zero.detach()}
    target = target.to(logits)
    boundary = dice = zero
    if boundary_weight:
        laplacian = logits.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]]).reshape(1, 1, 3, 3)
        edges = F.conv2d(target[:, None], laplacian, padding=1).abs().clamp(0, 1)[:, 0]
        edge_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * edges
        boundary = (crop_mask(edge_bce, boxes).mean(dim=(1, 2)) / area).sum()
    if dice_weight:
        # crop_mask can modify its input in-place on CPU. Preserve the sigmoid output
        # needed by autograd, and the target needed by the native BCE backward pass.
        prob = crop_mask(logits.sigmoid().clone(), boxes)
        gt = crop_mask(target.clone(), boxes)
        intersection = (prob * gt).sum(dim=(1, 2))
        denominator = prob.sum(dim=(1, 2)) + gt.sum(dim=(1, 2))
        dice = (1 - (2 * intersection + 1e-6) / (denominator + 1e-6)).sum()
    total = boundary_weight * boundary + dice_weight * dice
    return total, {"boundary": boundary.detach(), "dice": dice.detach()}


class BoundaryDiceSegmentationLoss(v8SegmentationLoss):
    """Keep native box/class/DFL/mask terms and refine only matched instance masks."""

    def __init__(self, model, boundary_weight: float, dice_weight: float):
        super().__init__(model)
        self.boundary_weight, self.dice_weight = boundary_weight, dice_weight
        self.applied_calls = 0
        self.component_totals: dict[str, torch.Tensor] = {}

    def single_mask_loss(self, gt_mask, pred, proto, xyxy, area):
        native = super().single_mask_loss(gt_mask, pred, proto, xyxy, area)
        if self.boundary_weight == self.dice_weight == 0:
            return native
        logits = torch.einsum("in,nhw->ihw", pred, proto)
        auxiliary, stats = mask_auxiliary_loss(
            logits, gt_mask, xyxy, area, self.boundary_weight, self.dice_weight
        )
        if len(pred):
            self.applied_calls += 1
            for name, value in stats.items():
                self.component_totals[name] = self.component_totals.get(name, 0) + value
        return native + auxiliary

    def activity(self) -> dict:
        """Diagnostic means are raw component sums per matched image call, before weights."""
        return {
            "criterion": type(self).__name__,
            "weights": {"boundary": self.boundary_weight, "dice": self.dice_weight},
            "applied_calls": self.applied_calls,
            "mean_components": {
                name: float(value.cpu()) / self.applied_calls
                for name, value in self.component_totals.items()
            },
        }


def register_auxiliary_loss(yolo, boundary_weight: float, dice_weight: float) -> None:
    """Install before training and leave an activity record; incompatible APIs fail loudly."""
    if boundary_weight == dice_weight == 0:
        return
    active: list[BoundaryDiceSegmentationLoss] = []

    def on_start(trainer):
        native = trainer.model.init_criterion()
        if type(native) is not v8SegmentationLoss:
            raise TypeError(
                f"unsupported auxiliary-loss criterion {type(native).__name__}; "
                "E2 requires the standard YOLO segmentation criterion"
            )
        criterion = BoundaryDiceSegmentationLoss(trainer.model, boundary_weight, dice_weight)
        trainer.model.criterion = criterion
        active[:] = [criterion]

    def on_end(trainer):
        if not active:
            raise RuntimeError("auxiliary loss was never applied: criterion was not initialised")
        criterion = active[0]
        path = Path(trainer.save_dir) / "auxiliary_loss.json"
        path.write_text(json.dumps(criterion.activity(), indent=2) + "\n")
        if criterion.applied_calls == 0:
            raise RuntimeError("auxiliary loss was never applied: no foreground masks matched")

    yolo.add_callback("on_train_start", on_start)
    yolo.add_callback("on_train_end", on_end)
