"""Everything mission_node does except talking to ROS, so it is testable without rclpy.

Messages are read and written by attribute (duck typing): the node passes generated ROS
messages, the tests pass SimpleNamespace objects. Every sign or unit change between ROS
conventions (FLU/ENU, rad/s) and uav_core (FRD/NED, deg) goes through uav_core.frames
(ADR-0003). The legacy mission_control_node skipped this for the MAVROS body velocity and
the IMU attitude, so lateral motion and yaw entered the mission mirrored.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from uav_core.config import CameraConfig, MissionConfig, RulebookConfig, load_mission_config
from uav_core.estimation.imu_sync import ImuSyncBuffer
from uav_core.frames import (
    enu_pose_to_mission,
    enu_quaternion_to_frd_euler_deg,
    flu_rates_to_frd_dps,
    flu_to_body_frd,
)
from uav_core.mission import MissionStateMachine
from uav_core.perception.camera import Calibration
from uav_core.types import Detection, FlightCommand, Phase, Round, SensorSnapshot, StepOutput

MAV_LANDED_STATE_ON_GROUND = 1
_LANDING_PHASES = (Phase.FIND_HELIPAD, Phase.LANDING)


def load_runner_config(
    config_yaml: str | Path | None = None,
    calibration: str | Path | None = None,
    spatial_search: bool = False,
) -> MissionConfig:
    """Load once at the boundary, using perception's rectified focal length when supplied."""
    cfg = load_mission_config(config_yaml) if config_yaml else MissionConfig()
    if calibration:
        matrix = Calibration.load(calibration).rectified_matrix()
        cfg = cfg.model_copy(update={"camera": CameraConfig(f_px=float(matrix[0, 0]))})
    if spatial_search:
        cfg = cfg.model_copy(
            update={
                "search": cfg.search.model_copy(update={"enabled": True}),
                "control": cfg.control.model_copy(update={"target_association": True}),
                "drop": cfg.drop.model_copy(
                    update={
                        "impact_radius_fraction": cfg.drop.impact_radius_fraction
                        if cfg.drop.impact_radius_fraction is not None
                        else 0.5,
                        "stable_release": cfg.drop.stable_release
                        if "stable_release" in cfg.drop.model_fields_set
                        else True,
                    }
                ),
            }
        )
    return cfg


class SensorState:
    """Latest FC altitude, rangefinder and body velocity, plus an IMU history for syncing
    the attitude to a frame's capture time. Inputs are in ROS conventions."""

    def __init__(self, imu_buffer_len: int):
        self._base = SensorSnapshot()
        self._imu = ImuSyncBuffer(imu_buffer_len)
        self._imu_last_s: float | None = None
        self._velocities: deque[tuple[float, float | None, float | None, float | None]] = deque(
            maxlen=imu_buffer_len
        )
        self._velocity_last_s: float | None = None
        self._imu_validity: deque[tuple[float, bool]] = deque(maxlen=imu_buffer_len)
        self._poses: deque[tuple[float, float, float, float]] = deque(maxlen=imu_buffer_len)
        self._home: tuple[float, float, float, float] | None = None

    def on_local_pose(
        self, stamp_s: float, east_m: float, north_m: float, orientation: Any
    ) -> None:
        q = orientation
        values = (stamp_s, east_m, north_m, q.x, q.y, q.z, q.w)
        if not all(math.isfinite(v) for v in values):
            return
        norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
        if norm < 1e-12 or (self._poses and stamp_s < self._poses[-1][0]):
            return
        _, _, heading = enu_quaternion_to_frd_euler_deg(
            q.x / norm, q.y / norm, q.z / norm, q.w / norm
        )
        self._poses.append((stamp_s, east_m, north_m, heading))

    def anchor_position(self, arm_s: float, max_age_s: float) -> None:
        # A missing ARM fix stays unavailable until reset/re-arm, never a later moving fix.
        self._home = next(
            (p for p in reversed(self._poses) if 0.0 <= arm_s - p[0] <= max_age_s), None
        )

    def clear_navigation(self) -> None:
        self._poses.clear()
        self._home = None

    def on_rel_alt(self, alt_m: float) -> None:
        self._base = replace(self._base, fc_alt_m=float(alt_m))

    def on_range(self, range_m: float, min_m: float, max_m: float) -> None:
        """sensor_msgs/Range; out-of-range readings are sentinels, not measurements."""
        if math.isfinite(range_m) and min_m <= range_m <= max_m:
            self._base = replace(self._base, tof_alt_m=float(range_m))

    def on_velocity_body_flu(
        self, vx: float, vy: float, vz: float = 0.0, *, stamp_s: float | None = None
    ) -> None:
        """Store finite body motion; stamped samples never borrow future frame data."""
        valid = all(math.isfinite(v) for v in (vx, vy, vz))
        if stamp_s is None:
            fwd, right, down, _ = (
                flu_to_body_frd(vx, vy, vz, 0.0) if valid else (None, None, None, None)
            )
            self._base = replace(self._base, of_vx_ms=fwd, of_vy_ms=right, of_vz_ms=down)
            return
        if not math.isfinite(stamp_s):
            # No time ordering is possible; require a new valid observation.
            self._velocities.clear()
            self._base = replace(self._base, of_vx_ms=None, of_vy_ms=None, of_vz_ms=None)
            return
        if self._velocity_last_s is not None and stamp_s < self._velocity_last_s:
            return
        self._velocity_last_s = stamp_s
        fwd, right, down, _ = (
            flu_to_body_frd(vx, vy, vz, 0.0) if valid else (None, None, None, None)
        )
        self._velocities.append((stamp_s, fwd, right, down))

    def on_imu(self, stamp_s: float, orientation: Any, angular_velocity: Any) -> None:
        """Invalid packets break stability without hiding earlier capture-time history."""
        q, w = orientation, angular_velocity
        if not math.isfinite(stamp_s):
            self._imu.clear()
            self._imu_validity.clear()
            return
        if self._imu_last_s is not None and stamp_s < self._imu_last_s:
            return
        self._imu_last_s = stamp_s
        valid = all(math.isfinite(v) for v in (q.x, q.y, q.z, q.w, w.x, w.y, w.z))
        norm = math.hypot(q.x, q.y, q.z, q.w) if valid else 0.0
        valid = valid and norm >= 1e-12
        self._imu_validity.append((stamp_s, valid))
        if not valid:
            return
        roll, pitch, yaw = enu_quaternion_to_frd_euler_deg(
            q.x / norm, q.y / norm, q.z / norm, q.w / norm
        )
        roll_rate, pitch_rate, yaw_rate = flu_rates_to_frd_dps(w.x, w.y, w.z)
        self._imu_last_s = stamp_s
        self._imu.push(
            stamp_s,
            SensorSnapshot(
                pitch_deg=pitch,
                roll_deg=roll,
                yaw_deg=yaw,
                pitch_rate_dps=pitch_rate,
                roll_rate_dps=roll_rate,
                yaw_rate_dps=yaw_rate,
                imu_stamp_s=stamp_s,
            ),
        )

    def snapshot(self, stamp_s: float) -> SensorSnapshot:
        """Latest altitude/velocity with the IMU sample nearest to stamp_s."""
        imu = self._imu.nearest(stamp_s)
        validity = next((v for v in reversed(self._imu_validity) if v[0] <= stamp_s), None)
        if validity is not None and not validity[1]:
            imu = None
        out = replace(self._base, stamp_s=stamp_s)
        if self._velocities:
            velocity = next((v for v in reversed(self._velocities) if v[0] <= stamp_s), None)
            if velocity is None:
                out = replace(out, of_vx_ms=None, of_vy_ms=None, of_vz_ms=None)
            else:
                vt, vx, vy, vz = velocity
                out = replace(out, of_vx_ms=vx, of_vy_ms=vy, of_vz_ms=vz, velocity_stamp_s=vt)
        pose = next((p for p in reversed(self._poses) if p[0] <= stamp_s), None)
        if pose is not None and self._home is not None:
            t, east, north, heading = pose
            _, home_east, home_north, home_heading = self._home
            x, y, yaw = enu_pose_to_mission(
                east, north, heading, home_east, home_north, home_heading
            )
            out = replace(out, nav_x_m=x, nav_y_m=y, nav_yaw_deg=yaw, nav_stamp_s=t)
        if imu is None:
            return out
        return replace(
            out,
            pitch_deg=imu.pitch_deg,
            roll_deg=imu.roll_deg,
            yaw_deg=imu.yaw_deg,
            pitch_rate_dps=imu.pitch_rate_dps,
            roll_rate_dps=imu.roll_rate_dps,
            yaw_rate_dps=imu.yaw_rate_dps,
            imu_stamp_s=imu.imu_stamp_s,
        )


@dataclass
class Watchdog:
    """Expires when nothing was fed for longer than timeout_s (never before the first feed)."""

    timeout_s: float
    last_s: float | None = None

    def feed(self, now_s: float) -> None:
        self.last_s = now_s

    def expired(self, now_s: float) -> bool:
        return self.last_s is not None and now_s - self.last_s > self.timeout_s


class MissionRunner:
    """The state machine plus the operator controls mission_node exposes."""

    def __init__(
        self,
        cfg: MissionConfig,
        round_: Round = Round.QUALIFIER,
        skip_takeoff: bool = False,
        rules: RulebookConfig | None = None,
    ):
        self.sm = MissionStateMachine(cfg, rules, round_)
        self.sensors = SensorState(cfg.estimation.imu_buffer_len)
        self.e_stopped = False
        self._skip_takeoff = skip_takeoff
        self._armed = False
        self._pose_max_age_s = cfg.search.pose_max_age_s
        self._on_ground: bool | None = None
        if skip_takeoff:
            self.sm.skip_takeoff()

    def step(
        self, stamp_s: float, detections: list[Detection], frame_size: tuple[int, int]
    ) -> StepOutput | None:
        if self.e_stopped:
            return None
        return self.sm.step(stamp_s, detections, self.sensors.snapshot(stamp_s), frame_size)

    def hover(self, reason: str) -> FlightCommand:
        """Zero-velocity command; the mission state is left untouched so it can resume."""
        return FlightCommand(phase=self.sm.phase, action=reason)

    def on_armed(self, armed: bool, now_s: float, connected: bool = True) -> bool:
        """The match clock starts on the ARM rising edge (rulebook). Returns True on it.

        MAVROS reports disarmed while the FC link is down and armed again on reconnect, so
        State without a connection is ignored, and an edge while the FC says airborne is a
        link glitch, not a new ARM: re-anchoring home there would misplace home mid-flight.
        """
        if not connected:
            return False
        rising = armed and not self._armed and self._on_ground is not False
        self._armed = armed
        if rising:
            self.sensors.anchor_position(now_s, self._pose_max_age_s)
            self.sm.start_match(now_s)
        return rising

    def on_landed_state(self, landed_state: int) -> bool:
        """Touchdown (ON_GROUND rising edge) during the helipad phases awards the landing.
        Returns True when it did. Touchdowns in other phases are not a scored landing."""
        on_ground = landed_state == MAV_LANDED_STATE_ON_GROUND
        rising = on_ground and self._on_ground is False
        self._on_ground = on_ground
        if rising and self.sm.phase in _LANDING_PHASES:
            self.sm.signal_landed()
            return True
        return False

    def reset(self) -> None:
        """Retry (rulebook §VII): mission back to the start, e-stop released."""
        self.sm.reset()
        self.sensors.clear_navigation()
        if self._skip_takeoff:
            self.sm.skip_takeoff()
        self.e_stopped = False
        self._armed = False

    def e_stop(self) -> None:
        self.e_stopped = True
