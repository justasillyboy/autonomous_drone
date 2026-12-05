"""mission_node logic without ROS: sensor conventions, watchdog, operator controls."""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest
from uav_core.config import MissionConfig
from uav_core.perception.camera import Calibration, Undistorter
from uav_core.types import Color, Detection, Phase, TargetClass
from uav_mission import bridge
from uav_mission.bridge import MAV_LANDED_STATE_ON_GROUND, MissionRunner, SensorState, Watchdog


def _quat_yaw(yaw_deg):
    h = math.radians(yaw_deg) / 2
    return NS(x=0.0, y=0.0, z=math.sin(h), w=math.cos(h))


def _quat_pitch(pitch_deg):
    h = math.radians(pitch_deg) / 2
    return NS(x=0.0, y=math.sin(h), z=0.0, w=math.cos(h))


ZERO = NS(x=0.0, y=0.0, z=0.0)


def test_runner_uses_the_same_rectified_intrinsics_as_perception(tmp_path):
    k = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    calib = Calibration(k, np.array([-0.25, 0.08, 0, 0, 0]), (640, 480), 0.1)
    path = tmp_path / "camera.npz"
    calib.save(path)
    config = tmp_path / "mission.yaml"
    config.write_text("camera:\n  f_px: 999\n")
    cfg = bridge.load_runner_config(config, path)
    assert cfg.camera.f_px == pytest.approx(Undistorter(calib).f_px)
    assert cfg.camera.f_px != 500.0 and cfg.drop == MissionConfig().drop


def test_runner_preserves_configured_intrinsics_without_a_calibration_file(tmp_path):
    path = tmp_path / "mission.yaml"
    path.write_text("camera:\n  f_px: 321\n")
    assert bridge.load_runner_config(path).camera.f_px == 321


def test_body_velocity_from_mavros_flu_becomes_frd():
    s = SensorState(10)
    s.on_velocity_body_flu(0.5, 0.2)  # forward, LEFT
    snap = s.snapshot(1.0)
    assert (snap.of_vx_ms, snap.of_vy_ms) == (0.5, -0.2)


def test_imu_yaw_and_pitch_become_frd_and_sync_to_the_frame_stamp():
    s = SensorState(10)
    s.on_imu(1.00, _quat_yaw(80.0), ZERO)  # ROS yaw 80 = heading 10 clockwise from north
    s.on_imu(1.10, _quat_pitch(-5.0), NS(x=0.0, y=math.radians(10), z=0.0))  # nose up
    early = s.snapshot(1.02)
    assert early.yaw_deg == pytest.approx(10.0)
    late = s.snapshot(1.09)
    assert late.pitch_deg == pytest.approx(5.0)
    assert late.pitch_rate_dps == pytest.approx(-10.0)


def test_all_zero_quaternion_is_ignored_and_ranges_are_validated():
    s = SensorState(10)
    s.on_imu(1.0, NS(x=0.0, y=0.0, z=0.0, w=0.0), ZERO)
    s.on_range(float("inf"), 0.1, 8.0)
    s.on_range(9.5, 0.1, 8.0)
    snap = s.snapshot(1.0)
    assert snap.yaw_deg is None and snap.tof_alt_m is None
    s.on_range(3.3, 0.1, 8.0)
    s.on_rel_alt(3.4)
    snap = s.snapshot(2.0)
    assert (snap.tof_alt_m, snap.fc_alt_m, snap.stamp_s) == (3.3, 3.4, 2.0)


def test_watchdog_needs_a_first_feed():
    w = Watchdog(0.5)
    assert not w.expired(100.0)
    w.feed(100.0)
    assert not w.expired(100.5) and w.expired(100.6)


def _centred_red():
    return Detection(
        TargetClass.CIRCLE, Color.RED, 320, 240, 60, (260, 180, 380, 300), 0.95, 0.9, False
    )


def test_runner_drops_and_e_stop_blocks_until_reset():
    r = MissionRunner(MissionConfig(), skip_takeoff=True)
    r.sensors.on_rel_alt(3.4)
    out = r.step(0.0, [_centred_red()], (640, 480))
    assert out.command.drop_ball and out.status.balls_dropped == 1
    r.e_stop()
    assert r.step(0.1, [_centred_red()], (640, 480)) is None
    hover = r.hover("E_STOP")
    assert (hover.vx, hover.vy, hover.vz, hover.drop_ball) == (0.0, 0.0, 0.0, False)
    r.reset()
    assert not r.e_stopped and r.sm.phase is Phase.SEARCHING and r.sm.status().score == 0


def test_arm_rising_edge_starts_the_clock_once():
    r = MissionRunner(MissionConfig())
    assert r.on_armed(True, 10.0) is True
    assert r.on_armed(True, 11.0) is False
    r.sensors.on_rel_alt(1.0)
    out = r.step(12.0, [], (640, 480))
    assert out.status.elapsed_s == pytest.approx(2.0)


def test_link_loss_does_not_count_as_a_new_arm():
    r = MissionRunner(MissionConfig())
    assert r.on_armed(True, 10.0) is True
    assert r.on_armed(False, 20.0, connected=False) is False  # heartbeat timed out
    assert r.on_armed(True, 21.0) is False  # reconnected: still the same flight


def test_airborne_arm_edge_keeps_the_home_anchor():
    """Seen in SITL under CPU load: MAVROS reported disarmed/armed mid-flight. Re-anchoring
    there made the mission believe it was home 14 m from the helipad."""
    r = MissionRunner(MissionConfig())
    r.sensors.on_local_pose(1.0, 10.0, 20.0, _quat_yaw(0))
    assert r.on_armed(True, 1.0) is True
    r.on_landed_state(2)  # airborne
    r.sensors.on_local_pose(50.0, 10.0, 6.0, _quat_yaw(0))
    assert r.on_armed(False, 50.0) is False
    assert r.on_armed(True, 50.0) is False
    snap = r.sensors.snapshot(50.1)
    assert (snap.nav_x_m, snap.nav_y_m) == pytest.approx((0.0, 14.0), abs=1e-9)  # nose east
    r.on_landed_state(MAV_LANDED_STATE_ON_GROUND)
    r.on_armed(False, 60.0)
    r.sensors.on_local_pose(60.0, 10.0, 6.0, _quat_yaw(0))
    assert r.on_armed(True, 60.0) is True  # a real re-arm on the ground re-anchors
    assert r.sensors.snapshot(60.1).nav_x_m == pytest.approx(0.0)


def test_touchdown_scores_only_during_the_helipad_phases():
    r = MissionRunner(MissionConfig(), skip_takeoff=True)
    assert r.on_landed_state(MAV_LANDED_STATE_ON_GROUND) is False  # on the ground at start
    r.on_landed_state(2)  # airborne
    assert r.on_landed_state(MAV_LANDED_STATE_ON_GROUND) is False  # SEARCHING: not a landing
    r.sm._ctx.phase = Phase.LANDING
    r.on_landed_state(2)
    assert r.on_landed_state(MAV_LANDED_STATE_ON_GROUND) is True
    assert r.sm.phase is Phase.COMPLETE and r.sm.status().score == 30


def test_fc_pose_uses_arm_home_heading_and_capture_time():
    r = MissionRunner(MissionConfig(), skip_takeoff=True)
    r.sensors.on_local_pose(1.0, 10.0, 20.0, _quat_yaw(180))  # nose west
    r.on_armed(True, 1.0)
    r.sensors.on_local_pose(2.0, 8.0, 21.0, _quat_yaw(90))
    r.sensors.on_local_pose(3.0, 7.0, 22.0, _quat_yaw(90))
    snap = r.sensors.snapshot(2.1)
    assert (snap.nav_x_m, snap.nav_y_m) == pytest.approx((2.0, 1.0))
    assert snap.nav_yaw_deg == pytest.approx(90.0)
    assert snap.nav_stamp_s == 2.0  # no future pose relative to capture
    r.reset()
    assert r.sensors.snapshot(3.1).nav_stamp_s is None


def test_arm_reanchors_prearm_pose_and_invalid_pose_is_ignored():
    r = MissionRunner(MissionConfig())
    r.sensors.on_local_pose(0.0, 0.0, 0.0, _quat_yaw(0))
    r.sensors.on_local_pose(1.0, 10.0, 20.0, _quat_yaw(0))
    r.on_armed(True, 1.0)
    r.sensors.on_local_pose(2.0, 12.0, 19.0, _quat_yaw(0))
    for e, q in [
        (float("nan"), _quat_yaw(0)),
        (12, NS(x=0, y=0, z=0, w=0)),
        (12, NS(x=0, y=0, z=float("inf"), w=1)),
    ]:
        r.sensors.on_local_pose(3.0, e, 19.0, q)
    snap = r.sensors.snapshot(3.0)
    assert (snap.nav_x_m, snap.nav_y_m, snap.nav_stamp_s) == pytest.approx((2, 1, 2))


def test_spatial_search_is_explicitly_enabled_at_simulation_boundary():
    assert not bridge.load_runner_config().search.enabled
    assert bridge.load_runner_config(spatial_search=True).search.enabled


def test_stale_prearm_pose_cannot_define_home_after_arm():
    r = MissionRunner(bridge.load_runner_config(spatial_search=True))
    r.sensors.on_local_pose(0.0, 0.0, 0.0, _quat_yaw(0))
    r.on_armed(True, 100.0)
    r.sensors.on_local_pose(100.1, 10.0, 0.0, _quat_yaw(0))
    assert r.sensors.snapshot(100.2).nav_x_m is None
    r.reset()
    r.sensors.on_local_pose(101.0, 10.0, 0.0, _quat_yaw(0))
    r.on_armed(True, 101.0)
    assert r.sensors.snapshot(101.1).nav_x_m == 0


def test_stamped_velocity_uses_past_sample_and_converts_vertical_flu():
    s = SensorState(3)
    s.on_velocity_body_flu(0.1, 0.2, 0.3, stamp_s=1.0)
    s.on_velocity_body_flu(4.0, 5.0, 6.0, stamp_s=1.2)
    snap = s.snapshot(1.1)
    assert (snap.of_vx_ms, snap.of_vy_ms, snap.of_vz_ms) == (0.1, -0.2, -0.3)
    assert snap.velocity_stamp_s == 1.0
    early = s.snapshot(0.9)
    assert early.of_vx_ms is None and early.velocity_stamp_s is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_invalid_motion_blocks_affected_capture_without_erasing_earlier_history(bad):
    s = SensorState(3)
    s.on_velocity_body_flu(0.1, 0.2, 0.3, stamp_s=1.0)
    s.on_velocity_body_flu(bad, 0.0, 0.0, stamp_s=1.1)
    s.on_velocity_body_flu(9.0, 9.0, 9.0, stamp_s=0.9)
    assert s.snapshot(1.05).of_vx_ms == 0.1
    snap = s.snapshot(1.2)
    assert snap.of_vx_ms is None and snap.velocity_stamp_s == 1.1
    s.on_velocity_body_flu(0.0, 0.0, 0.0, stamp_s=bad)
    assert s.snapshot(1.2).of_vx_ms is None


def test_imu_preserves_sample_time_yaw_rate_and_normalizes_quaternion():
    s = SensorState(4)
    q = _quat_pitch(-10)
    q = NS(**{k: 3 * v for k, v in vars(q).items()})
    s.on_imu(1.0, q, NS(x=0.0, y=0.0, z=math.radians(2)))
    snap = s.snapshot(1.05)
    assert snap.pitch_deg == pytest.approx(10)
    assert snap.imu_stamp_s == 1.0 and snap.yaw_rate_dps == pytest.approx(-2)
    s.on_imu(1.1, q, NS(x=float("nan"), y=0.0, z=0.0))
    s.on_imu(1.2, NS(x=0.0, y=float("inf"), z=0.0, w=1.0), ZERO)
    s.on_imu(0.9, _quat_yaw(0), ZERO)
    assert s.snapshot(1.05).imu_stamp_s == 1.0
    assert s.snapshot(1.2).imu_stamp_s is None
    s.on_imu(float("nan"), q, ZERO)
    assert s.snapshot(1.2).imu_stamp_s is None


def test_spatial_mode_enables_stability_unless_explicitly_overridden(tmp_path):
    assert not bridge.load_runner_config().drop.stable_release
    assert bridge.load_runner_config(spatial_search=True).drop.stable_release
    path = tmp_path / "mission.yaml"
    path.write_text("drop:\n  stable_release: false\n")
    assert not bridge.load_runner_config(path, spatial_search=True).drop.stable_release


@pytest.mark.parametrize("packet", ["velocity", "imu", "velocity_stamp", "imu_stamp"])
def test_invalid_packet_breaks_continuous_stability_through_runner(packet):
    cfg = MissionConfig.model_validate({"drop": {"stable_release": True}})
    runner = MissionRunner(cfg, skip_takeoff=True)
    runner.sensors.on_rel_alt(3.25)
    for t in (0, 0.1, 0.2, 0.3, 0.4):
        runner.sensors.on_velocity_body_flu(0, 0, 0, stamp_s=t)
        runner.sensors.on_imu(t, _quat_yaw(90), ZERO)
        assert not runner.step(t, [_centred_red()], (640, 480)).command.drop_ball
    if packet.startswith("velocity"):
        runner.sensors.on_velocity_body_flu(
            float("nan") if packet == "velocity" else 0,
            0,
            0,
            stamp_s=float("nan") if packet == "velocity_stamp" else 0.5,
        )
        runner.sensors.on_imu(0.5, _quat_yaw(90), ZERO)
    else:
        runner.sensors.on_imu(
            float("nan") if packet == "imu_stamp" else 0.5,
            _quat_yaw(90),
            NS(x=float("nan"), y=0, z=0) if packet == "imu" else ZERO,
        )
        runner.sensors.on_velocity_body_flu(0, 0, 0, stamp_s=0.5)
    assert not runner.step(0.5, [_centred_red()], (640, 480)).command.drop_ball
    for t in (0.6, 0.7, 0.8, 0.9, 1):
        runner.sensors.on_velocity_body_flu(0, 0, 0, stamp_s=t)
        runner.sensors.on_imu(t, _quat_yaw(90), ZERO)
        assert not runner.step(t, [_centred_red()], (640, 480)).command.drop_ball
    runner.sensors.on_velocity_body_flu(0, 0, 0, stamp_s=1.1)
    runner.sensors.on_imu(1.1, _quat_yaw(90), ZERO)
    assert runner.step(1.1, [_centred_red()], (640, 480)).command.drop_ball
