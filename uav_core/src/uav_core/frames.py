"""Frame conventions and conversions, kept in one place.

- Body FRD (what FlightCommand uses): +x forward, +y right, +z down; yaw rate positive
  clockwise seen from above, in deg/s.
- ROS body FLU (REP 103, what MAVROS expects): +x forward, +y left, +z up; yaw rate positive
  counter-clockwise, in rad/s.
- Mission world frame: x along the drone's nose when it became active (yaw_0), y to the right
  of that. Yaw angles are degrees, positive clockwise.
- ROS attitude (sensor_msgs/Imu): body FLU relative to ENU, rates in rad/s about FLU axes.
  In FRD, pitch and yaw change sign and the heading is measured from north (NED).

The 2-D rotations use numpy's cos/sin so the port reproduces the legacy floats exactly.
"""

from __future__ import annotations

import math

import numpy as np


def body_frd_to_flu(
    vx: float, vy: float, vz: float, yaw_rate_dps: float
) -> tuple[float, float, float, float]:
    """Return (vx, vy, vz, yaw_rate_rad_s) in ROS body FLU."""
    return vx, -vy, -vz, -math.radians(yaw_rate_dps)


def flu_to_body_frd(
    vx: float, vy: float, vz: float, yaw_rate_rad_s: float
) -> tuple[float, float, float, float]:
    """Inverse of body_frd_to_flu; yaw rate comes back in deg/s."""
    return vx, -vy, -vz, -math.degrees(yaw_rate_rad_s)


def wrap_deg(angle_deg: float) -> float:
    """Wrap an angle to [-180, 180)."""
    return ((angle_deg + 180.0) % 360.0) - 180.0


def cos_sin_deg(angle_deg: float) -> tuple[float, float]:
    rad = np.deg2rad(angle_deg)
    return float(np.cos(rad)), float(np.sin(rad))


def rotate(x: float, y: float, cos_a: float, sin_a: float) -> tuple[float, float]:
    """Rotate (x, y) by +a: body -> world when a is the relative yaw."""
    return cos_a * x - sin_a * y, sin_a * x + cos_a * y


def rotate_inverse(x: float, y: float, cos_a: float, sin_a: float) -> tuple[float, float]:
    """Rotate (x, y) by -a: world -> body when a is the relative yaw."""
    return cos_a * x + sin_a * y, -sin_a * x + cos_a * y


def flu_rates_to_frd_dps(
    p_rad_s: float, q_rad_s: float, r_rad_s: float
) -> tuple[float, float, float]:
    """Body rates about FLU axes (rad/s) -> (roll, pitch, yaw) rates about FRD axes (deg/s)."""
    return math.degrees(p_rad_s), -math.degrees(q_rad_s), -math.degrees(r_rad_s)


def enu_quaternion_to_frd_euler_deg(
    x: float, y: float, z: float, w: float
) -> tuple[float, float, float]:
    """ROS orientation (FLU body in ENU) -> (roll, pitch, heading) in degrees, FRD in NED.

    Roll keeps its sign (right wing down is positive in both); pitch flips (nose up is
    positive in FRD); the heading is 90 deg - ENU yaw, i.e. clockwise from north, wrapped.
    """
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(roll), -math.degrees(pitch), wrap_deg(90.0 - math.degrees(yaw))


def enu_pose_to_mission(
    east_m: float,
    north_m: float,
    heading_deg: float,
    home_east_m: float,
    home_north_m: float,
    home_heading_deg: float,
) -> tuple[float, float, float]:
    """FC ENU pose -> home-relative forward/right and clockwise relative heading."""
    forward, right = rotate_inverse(
        north_m - home_north_m, east_m - home_east_m, *cos_sin_deg(home_heading_deg)
    )
    return forward, right, wrap_deg(heading_deg - home_heading_deg)


def body_frd_to_level(
    vx: float, vy: float, vz: float, *, roll_deg: float, pitch_deg: float
) -> tuple[float, float, float]:
    """Body FRD -> level FRD at the same heading: Ry(pitch) Rx(roll)."""
    cr, sr = cos_sin_deg(roll_deg)
    cp, sp = cos_sin_deg(pitch_deg)
    y, z = cr * vy - sr * vz, sr * vy + cr * vz
    return cp * vx + sp * z, y, -sp * vx + cp * z


def image_offset_to_level_frd(
    dx: float, dy: float, altitude_m: float, f_px: float, *, roll_deg: float, pitch_deg: float
) -> tuple[float, float] | None:
    """Intersect a down-camera ray with the horizontal plane below it.

    Camera right/down/optical axes are body right/back/down. Reject rays at or above
    the horizon rather than turning them into plausible release positions.
    """
    if not all(math.isfinite(v) for v in (dx, dy, altitude_m, f_px, roll_deg, pitch_deg)):
        return None
    if altitude_m <= 0 or f_px <= 0:
        return None
    x, y, z = body_frd_to_level(-dy / f_px, dx / f_px, 1, roll_deg=roll_deg, pitch_deg=pitch_deg)
    if z <= 1e-9:
        return None
    return x * altitude_m / z, y * altitude_m / z


def level_frd_to_image_offset(
    forward_m: float, right_m: float, altitude_m: float, f_px: float
) -> tuple[float, float]:
    """Level heading-frame ground point -> virtual down-camera pixel offsets."""
    return right_m * f_px / altitude_m, -forward_m * f_px / altitude_m
