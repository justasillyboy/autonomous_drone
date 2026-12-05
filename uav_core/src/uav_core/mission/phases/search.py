"""SEARCHING / TARGETING front half: pick the circle to fly to, or coast when it is lost."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from uav_core.config import FireTarget
from uav_core.mission.context import MissionContext, clear_smoothing, command, reset_tracking
from uav_core.mission.timers import reached
from uav_core.perception.altitude_vision import altitude_from_diameter
from uav_core.perception.geometry import diameter_ratio
from uav_core.types import AltSource, Color, Detection, FlightCommand, Phase, TargetClass


@dataclass(frozen=True, slots=True)
class TargetLock:
    z_drop: float  # altitude used for the drop decision
    z_source: AltSource
    cx: int
    cy: int
    radius: int
    color: Color
    tof_low_blocks: bool  # ToF says below the drop window
    edge_clipped: bool  # radius untrustworthy: no drop, hold altitude


def select_target(
    ctx: MissionContext,
    target: FireTarget,
    detections: Sequence[Detection],
    frame_w: int,
    frame_h: int,
    altitude_m: float | None,
    alt_source: AltSource,
    tof_alt_m: float | None,
) -> TargetLock | None:
    """Acquire nearest the frame centre, optionally retaining the current instance.

    Only circles of the target's colour feed the vision altitude, since only their real
    diameter is known; the scored-zone test uses that circle's own altitude (the hardware
    altitude when there is one). See ADR-0010 for the legacy behaviour this replaces.
    """
    cfg = ctx.cfg
    f_px = cfg.camera.f_px
    frame_cx, frame_cy = frame_w // 2, frame_h // 2
    fallback_z = ctx.last_z_est if ctx.last_z_est is not None else cfg.drop.altitude_target_m
    tof_low = tof_alt_m is not None and tof_alt_m < cfg.drop.altitude_min_m
    associate = cfg.control.target_association or (cfg.drop.stable_release and not target.moving)
    reference = ctx.association.latest_position if associate and ctx.smooth_cx is not None else None
    ref_x, ref_y = reference if reference is not None else (frame_cx, frame_cy)
    best: TargetLock | None = None
    best_offset = 0
    for det in detections:
        if det.cls is not TargetClass.CIRCLE or det.color != target.color:
            continue
        if diameter_ratio(det.radius, frame_w) > cfg.drop.max_fire_diameter_ratio:
            continue
        z_vis = (
            fallback_z
            if det.edge_clipped
            else altitude_from_diameter(det.radius * 2.0, target.diameter_m, f_px)
        )
        z_ref = altitude_m if altitude_m is not None else z_vis
        if ctx.scored.contains(det.cx, det.cy, z_ref, frame_cx, frame_cy, f_px):
            continue
        if not det.edge_clipped:
            ctx.last_z_est = z_vis
        if altitude_m is not None:
            z_drop, z_src = altitude_m, alt_source
        else:
            z_drop, z_src = z_vis, AltSource.VIS
        offset = (det.cx - ref_x) ** 2 + (det.cy - ref_y) ** 2
        if best is None or offset < best_offset:
            best = TargetLock(
                z_drop,
                z_src,
                det.cx,
                det.cy,
                det.radius,
                det.color,
                tof_low and not det.edge_clipped,
                det.edge_clipped,
            )
            best_offset = offset
    if (
        best is not None
        and reference is not None
        and best_offset > (best.radius + (ctx.tracked_radius_px or best.radius)) ** 2
    ):
        # Disjoint discs cannot be the same instance. Never interpolate their centres.
        reset_tracking(ctx)
        return select_target(
            ctx, target, detections, frame_w, frame_h, altitude_m, alt_source, tof_alt_m
        )
    return best


def on_target_missing(ctx: MissionContext, dt: float) -> FlightCommand:
    """Hold the last velocity (zero-order hold) for no_detect_timeout_s, then RECOVERY.
    Braking would pitch the camera up and lose a target hidden only by glare."""
    ctx.release_stable.reset()
    ctx.release_last_t = None
    if reached(ctx.no_detect.tick(dt), ctx.cfg.timing.no_detect_timeout_s):
        clear_smoothing(ctx)
        ctx.pid_x.reset()
        ctx.pid_y.reset()
        ctx.coast_vx = ctx.coast_vy = ctx.coast_vz = 0.0
        ctx.recovery.reset()
        ctx.phase = Phase.RECOVERY
        return command(ctx, "ENTERING_RECOVERY")
    return command(ctx, "ZOH_COAST", vx=ctx.coast_vx, vy=ctx.coast_vy, vz=ctx.coast_vz)
