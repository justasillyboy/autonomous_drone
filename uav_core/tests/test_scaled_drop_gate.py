"""Small targets cannot use a fixed pixel allowance larger than the circle itself."""

import pytest
from pydantic import ValidationError
from uav_core.config import (
    CameraConfig,
    ControlConfig,
    DropConfig,
    FireTarget,
    MissionConfig,
    PidGains,
    RulebookConfig,
)
from uav_core.mission import MissionStateMachine
from uav_core.types import Color, Detection, SensorSnapshot, TargetClass


def step(cx=340, cy=240, radius=13, fraction=0.5):
    cfg = MissionConfig(
        camera=CameraConfig(f_px=214.35788031722228),
        control=ControlConfig(pid_qualifier=PidGains(kp=0, ki=0, kd=0)),
        drop=DropConfig(impact_radius_fraction=fraction),
    )
    rules = RulebookConfig(
        qualifier_targets=(FireTarget(color=Color.BLUE, label="F5", points=50, diameter_m=0.4),)
    )
    sm = MissionStateMachine(cfg, rules)
    sm.skip_takeoff()
    d = Detection(
        TargetClass.CIRCLE,
        Color.BLUE,
        cx,
        cy,
        radius,
        (cx - radius, cy - radius, cx + radius, cy + radius),
        0.95,
        0.9,
        False,
    )
    return sm.step(0, [d], SensorSnapshot(fc_alt_m=3.25), (640, 480))


def test_small_circle_blocks_error_that_legacy_pixel_gate_accepts():
    assert step(fraction=None).command.drop_ball
    assert not step(fraction=0.5).command.drop_ball


def test_circle_gate_uses_radial_distance_instead_of_a_square():
    assert not step(cx=329, cy=249, radius=20).command.drop_ball
    assert step(cx=325, cy=245, radius=20).command.drop_ball


def test_large_circle_cannot_relax_the_configured_pixel_cap():
    assert not step(cx=350, radius=100).command.drop_ball


def test_centered_small_circle_can_still_release():
    assert step(cx=320, radius=13).command.drop_ball


@pytest.mark.parametrize("fraction", [0, -0.1, 1.1])
def test_impact_radius_fraction_is_validated(fraction):
    with pytest.raises(ValidationError, match=r"greater than 0|less than or equal to 1"):
        DropConfig(impact_radius_fraction=fraction)
