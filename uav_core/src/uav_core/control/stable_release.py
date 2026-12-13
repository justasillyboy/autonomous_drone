"""Measured motion and level-camera geometry for stationary-target release gates."""

from __future__ import annotations

import math
from dataclasses import dataclass

from uav_core.frames import (
    body_frd_to_level,
    image_offset_to_level_frd,
    level_frd_to_image_offset,
)
from uav_core.types import SensorSnapshot


@dataclass(frozen=True, slots=True)
class ReleaseObservation:
    cx: float
    cy: float
    vx: float
    vy: float
    vz: float
    angular_rate_dps: float


def observe_release(
    sensors: SensorSnapshot,
    stamp_s: float,
    cx: float,
    cy: float,
    frame_w: int,
    frame_h: int,
    altitude_m: float,
    f_px: float,
    max_age_s: float,
) -> ReleaseObservation | None:
    """No unavailable/invalid motion can qualify as a stationary observation."""
    s = sensors
    values = (
        stamp_s,
        s.velocity_stamp_s,
        s.imu_stamp_s,
        s.of_vx_ms,
        s.of_vy_ms,
        s.of_vz_ms,
        s.roll_deg,
        s.pitch_deg,
        s.roll_rate_dps,
        s.pitch_rate_dps,
        s.yaw_rate_dps,
    )
    if any(v is None or not math.isfinite(v) for v in values):
        return None
    if not 0 <= stamp_s - s.velocity_stamp_s <= max_age_s:
        return None
    if abs(stamp_s - s.imu_stamp_s) > max_age_s:
        return None
    point = image_offset_to_level_frd(
        cx - frame_w // 2,
        cy - frame_h // 2,
        altitude_m,
        f_px,
        roll_deg=s.roll_deg,
        pitch_deg=s.pitch_deg,
    )
    if point is None:
        return None
    dx, dy = level_frd_to_image_offset(*point, altitude_m, f_px)
    vx, vy, vz = body_frd_to_level(
        s.of_vx_ms, s.of_vy_ms, s.of_vz_ms, roll_deg=s.roll_deg, pitch_deg=s.pitch_deg
    )
    return ReleaseObservation(
        frame_w // 2 + dx,
        frame_h // 2 + dy,
        vx,
        vy,
        vz,
        math.hypot(s.roll_rate_dps, s.pitch_rate_dps, s.yaw_rate_dps),
    )


def measured_impact_offset(
    pred_x: float, pred_y: float, observation: ReleaseObservation, altitude_m: float, f_px: float
) -> tuple[float, float]:
    """Target-minus-impact error; inherit actual motion, including vertical fall speed."""
    v = observation.vz
    root = math.sqrt(v * v + 2 * 9.81 * altitude_m)
    # Algebraically equivalent positive roots; avoid cancellation for fast downward motion.
    fall_s = 2 * altitude_m / (root + v) if v >= 0 else (root - v) / 9.81
    drift_x, drift_y = level_frd_to_image_offset(
        observation.vx * fall_s, observation.vy * fall_s, altitude_m, f_px
    )
    return pred_x - drift_x, pred_y - drift_y
