"""Finite lawnmower coverage in the initial-nose mission frame. No ROS or truth input."""

from __future__ import annotations

import math

from uav_core.config import SearchConfig
from uav_core.frames import cos_sin_deg, rotate_inverse
from uav_core.types import SensorSnapshot


class CoverageSearch:
    def __init__(self, cfg: SearchConfig, start_x_m: float, start_y_m: float):
        self.cfg = cfg
        count = math.ceil(2 * cfg.half_width_m / cfg.lane_spacing_m)
        lanes = [-cfg.half_width_m + i * 2 * cfg.half_width_m / count for i in range(count + 1)]
        points = []
        for i, y in enumerate(lanes):
            ends = (cfg.x_min_m, cfg.x_max_m) if i % 2 == 0 else (cfg.x_max_m, cfg.x_min_m)
            points.extend((x, y) for x in ends)
        first = min(range(len(points)), key=lambda i: math.dist(points[i], (start_x_m, start_y_m)))
        self.waypoints = tuple(points[first:] + points[: first + 1])
        self.index = 0

    def velocity(self, x_m: float, y_m: float, yaw_deg: float) -> tuple[float, float] | None:
        """Advance reached waypoints; return a capped FRD velocity, or None on exhaustion."""
        while self.index < len(self.waypoints):
            velocity = velocity_to(self.cfg, x_m, y_m, *self.waypoints[self.index], yaw_deg)
            if velocity is not None:
                return velocity
            self.index += 1
        return None


def velocity_to(
    cfg: SearchConfig, x_m: float, y_m: float, goal_x_m: float, goal_y_m: float, yaw_deg: float
) -> tuple[float, float] | None:
    """Capped proportional FRD velocity toward a mission-frame point; None once within
    tolerance."""
    dx, dy = goal_x_m - x_m, goal_y_m - y_m
    distance = math.hypot(dx, dy)
    if distance <= cfg.tolerance_m:
        return None
    scale = min(cfg.gain, cfg.max_speed_ms / distance)
    return rotate_inverse(dx * scale, dy * scale, *cos_sin_deg(yaw_deg))


def fresh_pose(s: SensorSnapshot, t_s: float, cfg: SearchConfig) -> bool:
    values = (s.nav_x_m, s.nav_y_m, s.nav_yaw_deg, s.nav_stamp_s, s.fc_alt_m)
    return (
        all(v is not None and math.isfinite(v) for v in values)
        and 0.0 <= t_s - s.nav_stamp_s <= cfg.pose_max_age_s
        and s.fc_alt_m > 0.0
    )
