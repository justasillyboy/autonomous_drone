"""Release must wait for observed stability, independent of the PID's desired motion."""

import math
from dataclasses import replace

import pytest
from uav_core.config import (
    CameraConfig,
    ControlConfig,
    DropConfig,
    FireTarget,
    MissionConfig,
    RulebookConfig,
    TimingConfig,
)
from uav_core.mission import MissionStateMachine
from uav_core.types import Color, Detection, Round, SensorSnapshot, TargetClass


def mission(*, spatial=False, moving=False):
    cfg = MissionConfig(
        camera=CameraConfig(f_px=300),
        control=ControlConfig(target_association=True),
        drop=DropConfig(
            stable_release=True, impact_radius_fraction=0.5, scored_world_radius_m=0.05
        ),
    )
    if spatial:
        cfg = cfg.model_copy(update={"search": cfg.search.model_copy(update={"enabled": True})})
    targets = (
        FireTarget(
            label="F2" if moving else "F1", color=Color.RED, points=20, diameter_m=1, moving=moving
        ),
    )
    rules = RulebookConfig(qualifier_targets=targets, finals_targets=targets)
    sm = MissionStateMachine(cfg, rules, Round.FINALS if moving else Round.QUALIFIER)
    sm.skip_takeoff()
    return sm


def circle(cx=320, cy=240, radius=40, edge=False):
    return Detection(
        TargetClass.CIRCLE,
        Color.RED,
        cx,
        cy,
        radius,
        (cx - radius, cy - radius, cx + radius, cy + radius),
        0.95,
        0.99,
        edge,
    )


def sensors(t, **changes):
    return replace(
        SensorSnapshot(
            stamp_s=t,
            fc_alt_m=3.25,
            of_vx_ms=0,
            of_vy_ms=0,
            of_vz_ms=0,
            velocity_stamp_s=t,
            imu_stamp_s=t,
            pitch_deg=0,
            roll_deg=0,
            yaw_deg=0,
            pitch_rate_dps=0,
            roll_rate_dps=0,
            yaw_rate_dps=0,
        ),
        **changes,
    )


def step(sm, t, det=None, **changes):
    return sm.step(t, [circle() if det is None else det], sensors(t, **changes), (640, 480)).command


def test_centred_target_brakes_and_waits_half_a_second_of_actual_stability():
    sm = mission()
    for t in (0, 0.1, 0.2, 0.3, 0.4):
        cmd = step(sm, t)
        assert not cmd.drop_ball and (cmd.vx, cmd.vy) == (0, 0)
    assert step(sm, 0.5).drop_ball


def test_motion_opposite_to_pid_blocks_release_then_restarts_hold():
    sm = mission()
    for t in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        cmd = step(sm, t, of_vx_ms=-0.4)
        assert not cmd.drop_ball
        assert (cmd.vx, cmd.vy) == (0, 0)  # centred: brake actual motion
    for t in (0.7, 0.8, 0.9, 1, 1.1):
        assert not step(sm, t).drop_ball
    assert step(sm, 1.2).drop_ball


@pytest.mark.parametrize(
    "changes",
    [
        {"of_vx_ms": None},
        {"of_vy_ms": float("nan")},
        {"of_vz_ms": 0.06},
        {"of_vx_ms": 0.011},
        {"yaw_rate_dps": 2.1},
        {"imu_stamp_s": -0.3},
        {"velocity_stamp_s": -0.3},
        {"velocity_stamp_s": 3},
        {"pitch_deg": None},
    ],
)
def test_bad_or_excess_motion_never_qualifies_as_stable(changes):
    sm = mission()
    for i in range(10):
        assert not step(sm, i / 10, **changes).drop_ball


@pytest.mark.parametrize("spatial", [False, True])
def test_target_loss_immediately_clears_stability_even_during_coast(spatial):
    sm = mission(spatial=spatial)
    for t in (0, 0.1, 0.2, 0.3, 0.4):
        assert not step(sm, t).drop_ball
    sm.step(0.45, [], sensors(0.45), (640, 480))
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        assert not step(sm, t).drop_ball
    assert step(sm, 1).drop_ball


def test_long_gap_does_not_count_unobserved_time():
    sm = mission()
    for t in (0, 0.1, 0.2, 0.3, 0.4, 0.8, 0.9, 1, 1.1, 1.2):
        assert not step(sm, t).drop_ball
    assert step(sm, 1.3).drop_ball


def test_stale_data_resets_existing_hold():
    sm = mission()
    for t in (0, 0.1, 0.2, 0.3, 0.4):
        assert not step(sm, t).drop_ball
    assert not step(sm, 0.5, velocity_stamp_s=0).drop_ball
    for t in (0.6, 0.7, 0.8, 0.9, 1):
        assert not step(sm, t).drop_ball
    assert step(sm, 1.1).drop_ball


def test_camera_tilt_projects_before_pid_and_raw_exclusion_is_preserved():
    sm = mission()
    # A 5-degree nose-up attitude shifts the nadir target down 26.25 raw pixels.
    # Integer detection y=266 projects to within0.3px of the level-frame centre.
    det = circle(cy=266)
    for i in range(5):
        cmd = step(sm, i / 10, det, pitch_deg=5)
        assert (cmd.vx, cmd.vy) == (0, 0) and not cmd.drop_ball
    assert step(sm, 0.5, det, pitch_deg=5).drop_ball
    assert sm._ctx.scored.contains(320, 266, 3.25, 320, 240, 300)
    assert not sm._ctx.scored.contains(320, 240, 3.25, 320, 240, 300)


def test_raw_centred_target_is_not_aligned_when_tilted():
    sm = mission()
    cmd = step(sm, 0, pitch_deg=7)
    assert not cmd.drop_ball and cmd.vx > 0


def test_edge_altitude_and_radial_gates_still_block_release():
    for det, changes in (
        (circle(edge=True), {}),
        (circle(cx=335, cy=255), {}),
        (circle(), {"fc_alt_m": 3.0}),
    ):
        sm = mission()
        for i in range(10):
            assert not step(sm, i / 10, det, **changes).drop_ball


def test_moving_finals_target_keeps_predictive_release_without_stationary_gate():
    sm = mission(moving=True)
    assert sm.step(0, [circle()], SensorSnapshot(fc_alt_m=3.25), (640, 480)).command.drop_ball


def test_disjoint_instance_switch_cannot_inherit_previous_hold():
    sm = mission()
    for t in (0, 0.1, 0.2, 0.3, 0.4):
        assert not step(sm, t).drop_ball
    # New disjoint target lies left; then moves to centre. Its hold starts from scratch.
    assert not step(sm, 0.45, circle(cx=200, radius=10)).drop_ball
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        assert not step(sm, t).drop_ball
    assert step(sm, 1).drop_ball


def test_stability_tracks_instance_even_without_legacy_association_option():
    cfg = MissionConfig(drop=DropConfig(stable_release=True))
    sm = MissionStateMachine(cfg)
    sm.skip_takeoff()
    for t in (0, 0.1, 0.2, 0.3, 0.4):
        assert not step(sm, t, circle(cx=310, radius=5)).drop_ball
    assert not step(sm, 0.5, circle(cx=330, radius=5)).drop_ball


def test_delayed_servo_release_keeps_next_target_motion_zero_until_hold_expires():
    cfg = MissionConfig(drop=DropConfig(stable_release=True))
    sm = MissionStateMachine(cfg)
    sm.skip_takeoff()
    for t in (0, 0.1, 0.2, 0.3, 0.4):
        assert not step(sm, t).drop_ball
    assert step(sm, 0.5).drop_ball
    for t in (0.533, 0.6, 0.75, 1, 1.49):
        cmd = step(sm, t, circle(cx=450, cy=150))
        assert (cmd.vx, cmd.vy, cmd.vz, cmd.yaw_rate_dps) == (0, 0, 0, 0)
        assert not cmd.drop_ball
    cmd = step(sm, 1.5, circle(cx=450, cy=150))
    assert math.hypot(cmd.vx, cmd.vy) > 0


def test_last_ball_holds_before_searching_for_helipad_even_when_no_target_visible():
    sm = mission()
    for t in (0, 0.1, 0.2, 0.3, 0.4):
        assert not step(sm, t).drop_ball
    assert step(sm, 0.5).drop_ball
    for t in (0.6, 1, 1.49):
        cmd = sm.step(t, [], sensors(t), (640, 480)).command
        assert (cmd.vx, cmd.vy, cmd.vz, cmd.yaw_rate_dps) == (0, 0, 0, 0)
        assert not cmd.drop_ball


@pytest.mark.parametrize("early,deadline", [(285, 295.1), (285, 300.1), (299, 295.1), (299, 300.1)])
def test_forced_descent_deadline_overrides_configured_servo_hold(early, deadline):
    sm = MissionStateMachine(
        MissionConfig(
            drop=DropConfig(stable_release=True, stable_release_hold_s=20),
            timing=TimingConfig(land_early_at_s=early),
        )
    )
    sm.skip_takeoff()
    sm.start_match(0)
    for t in (284, 284.1, 284.2, 284.3, 284.4):
        assert not step(sm, t).drop_ball
    assert step(sm, 284.5).drop_ball
    assert step(sm, 285.1).action == "RELEASE_HOLD"
    cmd = step(sm, deadline)
    assert cmd.action == "FORCE_LAND_CLOCK" and cmd.vz > 0 and not cmd.drop_ball
