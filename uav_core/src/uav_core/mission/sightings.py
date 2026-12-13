"""Where fire circles were seen, in the home-relative mission frame. No ROS or truth input.

While the drone works on one target, others pass through the frame (over F2, F4 is in view).
The coverage route forgets them and sweeps the field again; the spatial search instead flies
first to the nearest remembered circle of the next target's colour. A spot is trusted after
`min_count` sightings, never revisited once a ball was dropped there, and forgotten when the
drone reaches it without locking on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uav_core.frames import cos_sin_deg, rotate
from uav_core.mission.scoring import pixel_to_world
from uav_core.types import Color


def ground_position(
    cx: float,
    cy: float,
    frame_w: int,
    frame_h: int,
    altitude_m: float,
    f_px: float,
    nav_x_m: float,
    nav_y_m: float,
    nav_yaw_deg: float,
) -> tuple[float, float]:
    """Pixel of a downward camera -> mission-frame ground point. Image up is the nose
    (forward) and image right is right, as in the targeting PIDs; tilt is neglected."""
    right, down = pixel_to_world(cx, cy, frame_w // 2, frame_h // 2, altitude_m, f_px)
    dx, dy = rotate(-down, right, *cos_sin_deg(nav_yaw_deg))
    return nav_x_m + dx, nav_y_m + dy


@dataclass(slots=True)
class _Spot:
    color: Color
    x: float
    y: float
    count: int = 1


class SightingMap:
    def __init__(self, merge_radius_m: float, min_count: int):
        if merge_radius_m <= 0.0 or min_count < 1:
            raise ValueError("merge radius must be positive and min_count at least 1")
        self._radius_m, self._min_count = merge_radius_m, min_count
        self._spots: list[_Spot] = []
        self._scored: list[tuple[float, float]] = []

    def _near(self, x: float, y: float, px: float, py: float) -> bool:
        return math.hypot(x - px, y - py) < self._radius_m

    def observe(self, color: Color, x: float, y: float) -> None:
        if any(self._near(x, y, sx, sy) for sx, sy in self._scored):
            return
        same = [s for s in self._spots if s.color is color and self._near(x, y, s.x, s.y)]
        if not same:
            self._spots.append(_Spot(color, x, y))
            return
        spot = min(same, key=lambda s: math.hypot(x - s.x, y - s.y))
        spot.count += 1  # running mean: later sightings refine the position
        spot.x += (x - spot.x) / spot.count
        spot.y += (y - spot.y) / spot.count

    def mark_scored(self, x: float, y: float) -> None:
        self._scored.append((x, y))
        self._spots = [s for s in self._spots if not self._near(x, y, s.x, s.y)]

    def forget(self, color: Color, x: float, y: float) -> None:
        self._spots = [
            s for s in self._spots if s.color is not color or not self._near(x, y, s.x, s.y)
        ]

    def nearest(self, color: Color, x: float, y: float) -> tuple[float, float] | None:
        confirmed = [s for s in self._spots if s.color is color and s.count >= self._min_count]
        if not confirmed:
            return None
        best = min(confirmed, key=lambda s: math.hypot(x - s.x, y - s.y))
        return best.x, best.y
