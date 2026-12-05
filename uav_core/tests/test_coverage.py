"""Coverage search is opt-in and consumes fresh FC pose, never simulated truth."""

from dataclasses import replace

import pytest
from pydantic import ValidationError
from uav_core.config import MissionConfig, SearchConfig
from uav_core.mission import MissionStateMachine
from uav_core.mission.coverage import CoverageSearch
from uav_core.types import Color, Detection, Phase, SensorSnapshot, TargetClass


def pose(t=0.0, x=0.0, y=0.0, yaw=0.0):
    return SensorSnapshot(
        fc_alt_m=3.4, nav_x_m=x, nav_y_m=y, nav_yaw_deg=yaw, nav_stamp_s=t, yaw_deg=yaw
    )


def machine(**search):
    sm = MissionStateMachine(MissionConfig(search=SearchConfig(enabled=True, **search)))
    sm.skip_takeoff()
    return sm


def test_route_commands_are_bounded_and_rotate_with_current_heading():
    cfg = SearchConfig()
    route = CoverageSearch(cfg, 0.0, 0.0)
    vx, vy = route.velocity(0.0, 0.0, 90.0)
    assert vx == pytest.approx(0.0, abs=1e-9)
    assert vy == pytest.approx(-cfg.max_speed_ms)
    assert all(
        cfg.x_min_m <= x <= cfg.x_max_m and abs(y) <= cfg.half_width_m for x, y in route.waypoints
    )


def test_route_visits_every_waypoint_then_exhausts_without_looping():
    route = CoverageSearch(SearchConfig(), 0.0, 0.0)
    for x, y in route.waypoints:
        route.velocity(x, y, 0.0)
    assert route.velocity(*route.waypoints[-1], 0.0) is None


@pytest.mark.parametrize(
    "updates",
    [
        {"nav_x_m": None},
        {"nav_y_m": float("nan")},
        {"nav_yaw_deg": float("inf")},
        {"nav_stamp_s": -1.0},
        {"nav_stamp_s": 100.0},
        {"fc_alt_m": None},
    ],
)
def test_unusable_navigation_hovers_without_consuming_target(updates):
    sm = machine()
    for i in range(50):
        out = sm.step(i / 30, [], replace(pose(i / 30), **updates), (640, 480))
        assert out.command.action == "SEARCH_WAIT_POSE"
        assert (out.command.vx, out.command.vy, out.command.vz) == (0, 0, 0)
        assert out.status.target_index == 0


def test_no_visual_target_moves_for_longer_than_legacy_skip_timeout():
    sm = machine()
    for i in range(150):
        out = sm.step(i / 30, [], pose(i / 30), (640, 480))
    assert out.command.action == "COVERAGE_SEARCH"
    assert out.command.vx > 0 and out.status.target_index == 0


def test_visual_target_takes_priority_and_reset_restarts_route():
    sm = machine()
    sm.step(0, [], pose(), (640, 480))
    red = Detection(
        TargetClass.CIRCLE, Color.RED, 320, 240, 60, (260, 180, 380, 300), 0.95, 0.9, False
    )
    out = sm.step(0.1, [red], pose(0.1), (640, 480))
    assert out.command.drop_ball and out.status.balls_dropped == 1
    sm.reset()
    sm.skip_takeoff()
    out = sm.step(0.2, [], pose(0.2), (640, 480))
    assert out.command.action == "COVERAGE_SEARCH" and out.status.target_index == 0


def test_match_deadline_still_forces_helipad():
    sm = machine()
    sm.step(0, [], pose(), (640, 480))
    out = sm.step(286, [], pose(286), (640, 480))
    assert out.status.phase in (Phase.FIND_HELIPAD, Phase.LANDING)
    assert out.command.action != "COVERAGE_SEARCH"


def test_legacy_default_still_skips_after_recovery():
    sm = MissionStateMachine(MissionConfig())
    sm.skip_takeoff()
    for i in range(150):
        out = sm.step(i / 30, [], SensorSnapshot(), (640, 480))
    assert out.status.target_index > 0


@pytest.mark.parametrize(
    "fields",
    [
        {"x_min_m": 20, "x_max_m": 10},
        {"lane_spacing_m": 0},
        {"x_max_m": float("inf")},
        {"max_speed_ms": float("nan")},
    ],
)
def test_invalid_search_config_fails_fast(fields):
    with pytest.raises(ValidationError):
        SearchConfig(**fields)


def test_coverage_exhaustion_advances_only_after_all_waypoints():
    sm = machine()
    sm.step(0, [], pose(), (640, 480))
    points = sm._ctx.coverage.waypoints
    for i, (x, y) in enumerate(points, 1):
        out = sm.step(i * 0.1, [], pose(i * 0.1, x, y), (640, 480))
    assert out.status.target_index == 1
    assert out.command.action == "SKIP_TARGET"


def test_stale_pose_holds_even_when_previous_odometry_is_outside_fence():
    sm = machine()
    sm._ctx.odom.anchor(50, 0)
    for i in range(100):
        out = sm.step(i / 30, [], SensorSnapshot(fc_alt_m=3.4), (640, 480))
    assert out.command.action == "SEARCH_WAIT_POSE"
    assert out.command.vx == out.command.vy == 0.0


def test_pose_mode_returns_to_home_before_any_helipad_descent():
    sm = machine()
    sm._ctx.phase = Phase.FIND_HELIPAD
    fake_pad = Detection(
        TargetClass.H_LANDING, None, 320, 240, 100, (20, 20, 620, 460), 0.9, 0.9, False
    )
    for i in range(150):
        out = sm.step(i / 30, [fake_pad], pose(i / 30, 12, 3), (640, 480))
        assert out.command.action == "RETURN_HOME"
        assert out.command.vx < 0 and out.command.vy < 0
        assert abs(out.command.vz) < 0.3
    out = sm.step(5.1, [fake_pad], pose(5.1, 0.1, 0.1), (640, 480))
    assert out.command.action == "LAND"


def test_home_return_waits_for_fresh_position_instead_of_blind_descent():
    sm = machine()
    sm._ctx.phase = Phase.FIND_HELIPAD
    for i in range(150):
        out = sm.step(i / 30, [], SensorSnapshot(fc_alt_m=3.4), (640, 480))
    assert out.command.action == "RTH_WAIT_POSE"
    assert out.command.vx == out.command.vy == out.command.vz == 0


def test_starting_at_a_far_endpoint_still_traverses_its_complete_lane():
    route = CoverageSearch(SearchConfig(), 19.0, -4.0)
    assert any(
        a == (3.5, -4.0) and b == (19.0, -4.0)
        for a, b in zip(route.waypoints, route.waypoints[1:], strict=False)
    )


def test_visual_landing_does_not_restart_home_return_after_small_correction():
    sm = machine()
    sm._ctx.phase = Phase.FIND_HELIPAD
    pad = Detection(TargetClass.H_LANDING, None, 320, 240, 100, (20, 20, 620, 460), 0.9, 0.9, False)
    out = sm.step(0, [pad], pose(0, 0.1, 0), (640, 480))
    assert out.command.action == "LAND"
    out = sm.step(0.1, [pad], replace(pose(0.1, 0.36, 0), fc_alt_m=1.0), (640, 480))
    assert out.command.action == "LAND"
    assert out.command.vz > 0
    sm.reset()
    sm.skip_takeoff()
    sm._ctx.phase = Phase.FIND_HELIPAD
    out = sm.step(0.2, [pad], pose(0.2, 12, 3), (640, 480))
    assert out.command.action == "RETURN_HOME"


def test_pose_mode_clock_emergency_descent_overrides_geofence():
    sm = machine()
    sm.step(0, [], pose(), (640, 480))
    for i in range(20):
        t = 296 + i * 0.1
        out = sm.step(t, [], pose(t, 25, 0), (640, 480))
    assert out.command.action == "FORCE_LAND_CLOCK"
    assert out.command.vz > 0
