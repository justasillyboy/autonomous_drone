"""Independent ray/ballistic fixtures for measured stationary releases."""

import math
from dataclasses import replace

import pytest
from uav_core.control import stable_release as release
from uav_core.types import SensorSnapshot

from uav_core import frames


def observation(**changes):
    sensors = SensorSnapshot(
        of_vx_ms=0.0,
        of_vy_ms=0.0,
        of_vz_ms=0.0,
        velocity_stamp_s=1.0,
        roll_deg=0.0,
        pitch_deg=0.0,
        imu_stamp_s=1.0,
        roll_rate_dps=0.0,
        pitch_rate_dps=0.0,
        yaw_rate_dps=0.0,
    )
    return release.observe_release(
        replace(sensors, **changes), 1.0, 320, 240, 640, 480, 3.0, 300, 0.2
    )


@pytest.mark.parametrize(
    "roll,pitch,want",
    [
        (0, 0, (0.6, 0.3)),
        (0, 30, (math.sqrt(3), 0)),
        (30, 0, (0, -math.sqrt(3))),
    ],
)
def test_rays_intersect_horizontal_target_plane(roll, pitch, want):
    dx, dy = (30, -60) if roll == pitch == 0 else (0, 0)
    got = frames.image_offset_to_level_frd(dx, dy, 3, 300, roll_deg=roll, pitch_deg=pitch)
    assert got == pytest.approx(want)


def test_nose_up_target_under_vehicle_projects_to_virtual_centre():
    got = frames.image_offset_to_level_frd(0, 300 / math.sqrt(3), 3, 300, roll_deg=0, pitch_deg=30)
    assert got == pytest.approx((0, 0), abs=1e-12)
    assert frames.body_frd_to_level(0, 0, 2, roll_deg=0, pitch_deg=30) == pytest.approx(
        (1, 0, math.sqrt(3))
    )
    assert frames.level_frd_to_image_offset(0.6, 0.3, 3, 300) == pytest.approx((30, -60))


@pytest.mark.parametrize(
    "alt,f,pitch", [(0, 300, 0), (3, 0, 0), (3, 300, 100), (3, 300, float("nan"))]
)
def test_invalid_or_upward_ray_fails_closed(alt, f, pitch):
    assert frames.image_offset_to_level_frd(0, 0, alt, f, roll_deg=0, pitch_deg=pitch) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"velocity_stamp_s": None},
        {"velocity_stamp_s": 1.01},
        {"velocity_stamp_s": 0.79},
        {"imu_stamp_s": None},
        {"imu_stamp_s": 1.21},
        {"imu_stamp_s": 0.79},
        {"of_vz_ms": None},
        {"of_vx_ms": float("nan")},
        {"pitch_deg": None},
        {"yaw_rate_dps": None},
        {"roll_rate_dps": float("inf")},
    ],
)
def test_unavailable_or_unsynchronized_motion_is_not_stationary(changes):
    assert observation(**changes) is None


def test_observation_preserves_level_motion_and_full_angular_norm():
    got = observation(of_vx_ms=0.3, of_vy_ms=0.4, of_vz_ms=0.5, roll_rate_dps=3, pitch_rate_dps=4)
    assert got is not None
    assert (got.cx, got.cy, got.vx, got.vy, got.vz, got.angular_rate_dps) == pytest.approx(
        (320, 240, 0.3, 0.4, 0.5, 5)
    )


@pytest.mark.parametrize("down_v,seconds", [(4.905, 1), (-4.905, 2)])
def test_measured_ballistic_drift_uses_actual_velocity_and_vertical_fall(down_v, seconds):
    obs = observation(of_vx_ms=1, of_vy_ms=2, of_vz_ms=down_v)
    # h=9.81, f=98.1: 10 pixels per metre. Right drift subtracts x;
    # forward drift adds image-y, independently of any PID setpoint.
    assert release.measured_impact_offset(3, 4, obs, 9.81, 98.1) == pytest.approx(
        (3 - 20 * seconds, 4 + 10 * seconds)
    )
