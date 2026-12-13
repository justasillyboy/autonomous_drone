"""A smoothed aim point must belong to one fire, not an average of distinct fires."""

from uav_core.config import (
    CameraConfig,
    ControlConfig,
    FireTarget,
    MissionConfig,
    RulebookConfig,
    SearchConfig,
)
from uav_core.mission import MissionStateMachine
from uav_core.types import Color, Detection, SensorSnapshot, TargetClass


def circle(cx):
    return Detection(
        TargetClass.CIRCLE,
        Color.YELLOW,
        cx,
        240,
        24,
        (cx - 24, 216, cx + 24, 264),
        0.95,
        0.9,
        False,
    )


def machine(spatial=False):
    rules = RulebookConfig(
        qualifier_targets=(FireTarget(color=Color.YELLOW, label="F3", points=30, diameter_m=0.6),)
    )
    sm = MissionStateMachine(
        MissionConfig(
            camera=CameraConfig(f_px=214.35788031722228),
            control=ControlConfig(target_association=True),
            search=SearchConfig(enabled=spatial),
        ),
        rules,
    )
    sm.skip_takeoff()
    return sm


def test_same_color_target_is_kept_when_another_becomes_nearer_the_frame_center():
    sm = machine()
    s = SensorSnapshot(fc_alt_m=3.25)
    assert not sm.step(0, [circle(81), circle(469)], s, (640, 480)).command.drop_ball
    out = sm.step(0.1, [circle(200), circle(469)], s, (640, 480))
    assert not out.command.drop_ball  # both measured circles are >100 px from centre
    assert out.command.vy > 0  # keep the circle first selected at x=469


def test_replacing_a_lost_circle_resets_smoothing_before_drop_decision():
    sm = machine()
    s = SensorSnapshot(fc_alt_m=3.25)
    sm.step(0, [circle(469)], s, (640, 480))
    out = sm.step(0.1, [circle(200)], s, (640, 480))
    assert not out.command.drop_ball
    assert out.command.vy < 0  # new circle is left; no intermediate aim point


def test_ego_motion_does_not_switch_identity_to_a_neighbor():
    sm = machine()
    velocity = -50 / (214.35788031722228 / 3.25) / 0.5
    for i in range(4):
        out = sm.step(
            i * 0.5,
            [circle(200 + 50 * i), circle(150 + 50 * i)],
            SensorSnapshot(fc_alt_m=3.25, pitch_deg=30, of_vx_ms=0, of_vy_ms=velocity),
            (640, 480),
        )
    assert out.command.vy > 0  # tracked350 is right; neighbor300 is left


def test_reacquisition_after_translation_cannot_mix_old_camera_coordinates():
    sm = machine(spatial=True)

    def sensors(t):
        return SensorSnapshot(
            fc_alt_m=3.25,
            of_vx_ms=0,
            of_vy_ms=0.7,
            nav_x_m=3.5,
            nav_y_m=0.7 * t,
            nav_yaw_deg=0,
            nav_stamp_s=t,
        )

    sm.step(0, [circle(469)], sensors(0), (640, 480))
    for i in range(1, 54):
        sm.step(i * 0.1, [], sensors(i * 0.1), (640, 480))
    out = sm.step(5.4, [circle(220)], sensors(5.4), (640, 480))
    assert not out.command.drop_ball
