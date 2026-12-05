"""Remembered circle sightings send the spatial search straight to targets already seen."""

import pytest
from uav_core.config import CameraConfig, MissionConfig, SearchConfig
from uav_core.mission import MissionStateMachine
from uav_core.mission.sightings import SightingMap, ground_position
from uav_core.types import Color, Detection, SensorSnapshot, TargetClass

F_PX = CameraConfig().f_px
ALT = 3.4


def pose(t=0.0, x=0.0, y=0.0, yaw=0.0):
    return SensorSnapshot(
        fc_alt_m=ALT, nav_x_m=x, nav_y_m=y, nav_yaw_deg=yaw, nav_stamp_s=t, yaw_deg=yaw
    )


def circle(color, cx=320, cy=240, radius=40):
    box = (cx - radius, cy - radius, cx + radius, cy + radius)
    return Detection(TargetClass.CIRCLE, color, cx, cy, radius, box, 0.95, 0.9, False)


def machine(**search):
    sm = MissionStateMachine(MissionConfig(search=SearchConfig(enabled=True, **search)))
    sm.skip_takeoff()
    return sm


# -- projection ---------------------------------------------------------------------------


def test_image_up_is_forward_and_image_right_is_right():
    x, y = ground_position(320, 140, 640, 480, ALT, F_PX, 0.0, 0.0, 0.0)
    assert x == pytest.approx(100 * ALT / F_PX) and y == pytest.approx(0.0)
    x, y = ground_position(420, 240, 640, 480, ALT, F_PX, 1.0, 2.0, 0.0)
    assert x == pytest.approx(1.0) and y == pytest.approx(2.0 + 100 * ALT / F_PX)


def test_projection_rotates_with_the_heading():
    x, y = ground_position(320, 140, 640, 480, ALT, F_PX, 0.0, 0.0, 90.0)  # nose to the right
    assert x == pytest.approx(0.0, abs=1e-9) and y == pytest.approx(100 * ALT / F_PX)


# -- map ----------------------------------------------------------------------------------


def test_observations_merge_per_colour_and_need_repeated_sightings():
    m = SightingMap(merge_radius_m=1.0, min_count=3)
    for k in range(3):
        m.observe(Color.YELLOW, 5.0 + 0.1 * k, 0.0)
    m.observe(Color.RED, 5.0, 0.0)
    m.observe(Color.YELLOW, 9.0, 0.0)  # far: a second yellow circle, seen once
    best = m.nearest(Color.YELLOW, 0.0, 0.0)
    assert best == pytest.approx((5.1, 0.0))
    assert m.nearest(Color.RED, 0.0, 0.0) is None  # one sighting is not enough
    assert m.nearest(Color.BLUE, 0.0, 0.0) is None


def test_nearest_prefers_the_closest_confirmed_sighting():
    m = SightingMap(merge_radius_m=1.0, min_count=1)
    m.observe(Color.YELLOW, 8.0, 0.0)
    m.observe(Color.YELLOW, 2.0, 3.0)
    assert m.nearest(Color.YELLOW, 0.0, 0.0) == pytest.approx((2.0, 3.0))
    assert m.nearest(Color.YELLOW, 9.0, 0.0) == pytest.approx((8.0, 0.0))


def test_scored_positions_are_never_revisited():
    m = SightingMap(merge_radius_m=1.0, min_count=1)
    m.observe(Color.YELLOW, 5.0, 0.0)
    m.mark_scored(5.2, 0.1)
    assert m.nearest(Color.YELLOW, 0.0, 0.0) is None
    m.observe(Color.YELLOW, 5.1, 0.0)  # the scored circle is still in view afterwards
    assert m.nearest(Color.YELLOW, 0.0, 0.0) is None


def test_forget_drops_a_sighting_that_was_not_there():
    m = SightingMap(merge_radius_m=1.0, min_count=1)
    m.observe(Color.BLUE, 5.0, 0.0)
    m.forget(Color.BLUE, 5.3, 0.0)
    assert m.nearest(Color.BLUE, 0.0, 0.0) is None


def test_invalid_map_parameters_fail_fast():
    with pytest.raises(ValueError):
        SightingMap(merge_radius_m=0.0, min_count=1)
    with pytest.raises(ValueError):
        SightingMap(merge_radius_m=1.0, min_count=0)


# -- mission ------------------------------------------------------------------------------


def _see_yellow_ahead_then_target_it(sm):
    """While red is the target, a yellow circle 100 px ahead is seen; then yellow is next."""
    for i in range(5):
        sm.step(i * 0.1, [circle(Color.YELLOW, cy=140)], pose(i * 0.1), (640, 480))
    sm._ctx.target_idx = next(i for i, t in enumerate(sm._ctx.targets) if t.color is Color.YELLOW)


def test_search_flies_to_a_remembered_circle_before_the_coverage_route():
    sm = machine()
    _see_yellow_ahead_then_target_it(sm)
    out = sm.step(0.6, [], pose(0.6), (640, 480))
    assert out.command.action == "SIGHTING_REVISIT"
    assert out.command.vx > 0 and out.command.vy == pytest.approx(0.0, abs=1e-9)


def test_reaching_an_empty_remembered_spot_falls_back_to_coverage():
    sm = machine()
    _see_yellow_ahead_then_target_it(sm)
    ahead = 100 * ALT / F_PX
    out = sm.step(0.6, [], pose(0.6, x=ahead), (640, 480))
    assert out.command.action == "COVERAGE_SEARCH"
    out = sm.step(0.7, [], pose(0.7), (640, 480))
    assert out.command.action == "COVERAGE_SEARCH"  # forgotten, not revisited again


def test_a_drop_marks_its_position_scored():
    sm = machine()
    red = circle(Color.RED)
    out = sm.step(0.0, [red], pose(0.0, x=4.0), (640, 480))
    assert out.status.balls_dropped == 1
    for i in range(5):  # the scored red circle stays in view: it must not become a target
        sm.step(0.1 + i * 0.1, [circle(Color.RED, cx=330)], pose(0.1 + i * 0.1, x=4.0), (640, 480))
    assert sm._ctx.sightings.nearest(Color.RED, 0.0, 0.0) is None


def test_revisit_can_be_disabled():
    sm = machine(revisit_sightings=False)
    _see_yellow_ahead_then_target_it(sm)
    out = sm.step(0.6, [], pose(0.6), (640, 480))
    assert out.command.action == "COVERAGE_SEARCH"
