# Release Stability Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline on the existing branch. Follow TDD and obtain one independent review after implementation. Preserve `.vscode/` and every experimental attempt.

**Goal:** Correct stationary-target releases using measured motion and attitude without selecting a floor material.

**Architecture:** Add timestamped three-axis sensor observations and frame projection helpers. An opt-in stationary-target path brakes while aligned and releases only after continuous measured stability; legacy/default and moving-F2 paths remain available.

**Tech Stack:** Existing Python/NumPy/Pydantic/ROS Jazzy and native Gazebo8 tests.

**Spec:** `docs/superpowers/specs/2026-11-06-release-stability-design.md`; approved upgrade spec sections6/8/9 and the owner's 6 November surface clarification.

## Global Constraints

- Conventions change only in `uav_core.frames`; preserve all legacy goldens.
- Default `drop.stable_release=False`; spatial ROS mode enables it only if not explicitly configured. Moving finals F2 retains the existing predictive path.
- Declare positive bounds: `stable_speed_ms=0.01`, `stable_vertical_speed_ms=0.05`, `stable_angular_rate_dps=2.0`, `stable_hold_s=0.5`, `stable_sensor_max_age_s=0.2`; regenerate the config reference.
- Keep plant/referee/contact parameters unchanged; report contact sweeps as numerical sensitivity, not physical calibration.
- No local/Pi training, host package/service changes, physical actuation, public release/push/merge. Heavy native/build/simulation work runs sequentially.

## Review Focus

- Missing/NaN/stale/future velocity or stale IMU must never masquerade as a stationary vehicle.
- Camera and forward/image-y signs must follow independent geometric fixtures, not the legacy drift formula.
- Association/exclusion remain in raw image coordinates when PID smoothing uses projected coordinates.
- Data/target gaps and target switches must clear continuous-stability progress.
- Preserve the default golden path and explicitly avoid imposing absolute zero velocity on moving finals F2.

### Task 1: Stamped motion observations and configuration

**Files:** `uav_core/src/uav_core/{types.py,config.py}`, `ros2_ws/src/uav_mission/uav_mission/{bridge.py,mission_node.py}`, `ros2_ws/src/uav_mission/test/test_bridge.py`, config tests/reference.

**Interfaces:** Append optional `of_vz_ms`, `velocity_stamp_s`, `imu_stamp_s`, `yaw_rate_dps` to `SensorSnapshot`. Extend `SensorState.on_velocity_body_flu(vx, vy, vz=0.0, *, stamp_s=None)`; retain legacy two-argument behaviour. Timestamped inputs use a bounded history and snapshot selects latest sample<=capture. Store normalized finite IMU attitude/rates and its original timestamp. `load_runner_config(spatial_search=True)` enables the new flag unless YAML explicitly supplies it.

- [x] Write bridge regressions for past-vs-future velocity selection, FLU z conversion, invalid/out-of-order data and IMU timestamp/yaw-rate preservation. Observe RED.
- [x] Add the minimal config/snapshot/history implementation and pass those regressions.
- [x] Pass explicit timestamp/z from `mission_node.on_velocity`; regenerate `docs/config-reference.md` and run focused config/bridge tests.

### Task 2: Geometric release observations

**Files:** `uav_core/src/uav_core/frames.py`, new `uav_core/src/uav_core/control/stable_release.py`, frame/control tests.

**Interfaces:** `body_frd_to_level(vx,vy,vz,*,roll_deg,pitch_deg)->tuple[float,float,float]`; `image_offset_to_level_frd(dx,dy,altitude_m,f_px,*,roll_deg,pitch_deg)->tuple[float,float]|None`; `level_frd_to_image_offset(forward,right,altitude_m,f_px)->tuple[float,float]`. `observe_release(sensors,stamp_s,cx,cy,frame_w,frame_h,altitude_m,f_px,max_age_s)->ReleaseObservation|None` returns virtual level-camera centre, level velocity and angular-rate norm. `measured_impact_offset(pred_x,pred_y,observation,altitude_m,f_px)->tuple[float,float]` uses actual motion and the positive ballistic root.

- [x] Write independently calculated projection/sign/freshness regressions, observe RED.
- [x] Implement with finite checks, positive ray/altitude and explicit frame helpers; verify GREEN.
- [x] Check zero tilt reproduces pinhole geometry; positive forward speed moves a centred impact error down the image. Vertical ballistic fixtures: altitude9.81m with down velocity4.905m/s gives1s; up velocity-4.905 gives2s.

### Task 3: Brake, stabilize and release

**Files:** `uav_core/src/uav_core/mission/{context.py,phases/targeting.py,phases/search.py}`, new `uav_core/tests/test_stable_release.py`.

**Interfaces:** Context owns `release_stable: HoldTimer` and `release_last_t: float|None`. Reset these with tracking clear and immediately on target/data loss. New stationary-target path projects before control EMA, uses measured impact, freezes integral/brakes while geometrically aligned, and releases after all gates hold continuously. A gap>sensor_max_age starts a new interval. Pass raw `lock.cx/cy` to existing exclusion bookkeeping.

- [x] Write actual mission regressions reproducing early release with motion opposing PID, stale data, manoeuvre tilt, hold timing, gaps, lost/replaced targets and invalid geometry. Observe RED.
- [x] Implement the minimal opt-in branch; verify braking and no release until observed continuous stability. Keep the original branch intact.
- [x] Run full Python coverage, ruff, format, import contracts and golden checks; retain failures and inspect results.

### Task 4: Native contact sensitivity and deployment validation

**Files:** native `uav_sim_plugins` test fixture/CMake and `uav_sim` integration test; experiment records/tracker.

**Interfaces:** A native test executable loads an actual generated world and writes stamped ball poses. Python uses production `ball_sdf` and `BallTracker` for nine floor-friction/restitution combinations, with unchanged ball restitution0.6, first-surface aim at0.1m from a0.2m target centre and inherited source motion bounded by the declared stability limits. Expect first rest within the target in the30s fixture; retain trajectories.

- [x] Add/run contact sensitivity tests against actual Gazebo, leaving production contact physics unchanged.
- [x] Build the corrected image, run full actual ROS/native tests, and obtain one independent review. Fix Important findings through regressions.
- [x] Deploy only isolated Pi application/workspace overlays, retaining hashes/base image and old attempts. Verify imports/inference/cleanup before flight-stack development missions.
- [x] Run separate development seeds0/101; report actual scores, failures and latency scope. Declare a fresh fixed main cohort only after its prerequisites hold; do not replace failed attempts.

### Task 5: Preserve stability while the servo request is in flight

Observed after sourcea828f47 fixed-layout development:180/200,5 spawns/4 rest events,F2 missed. At capture74.020 the gate commands zero and releases; at74.053 it already commands the next target (vx0.468,vy-0.5), while the ball appears at74.251 and inherits horizontal speed0.0387m/s. Parent translation remains near zero during the original hold; the next manoeuvre's angular point velocity, during servo/telemetry delay, is the leading cause. The initial velocity-estimator-bias hypothesis is not supported by the recorded parent trajectory.

- [x] Reproduce nonzero next-target commands before a delayed release using the real state machine; observe RED.
- [x] Add positive finite `drop.stable_release_hold_s=1.0s` as a declared engineering servo/telemetry allowance. Only successful stationary stable releases arm this hold; subsequent mission commands remain zero until its capture-time deadline, including the final return-home transition. Existing emergency/FC guards and the hard forced-descent clock retain priority. Regenerate config reference; legacy/moving releases remain unchanged.
- [x] Verify timing boundary/no repeated drop and last-ball/no-detection cases; run full Python/ROS checks. Preserve the already-running randomized sourcea828f47 attempt before rebuilding or deploying.
- [x] Deploy a new isolated overlay and predeclare new development attempts after the old pair completes. No floor/referee/contact changes; no main reliability claim until mission gates pass.
