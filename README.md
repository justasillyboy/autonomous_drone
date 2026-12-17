# autonomous_drone

[![CI](https://github.com/justasillyboy/autonomous_drone/actions/workflows/ci.yml/badge.svg)](https://github.com/justasillyboy/autonomous_drone/actions/workflows/ci.yml)

Autonomous fire-fighting UAV built for the Vietnamese "UAV Cứu Hỏa Cứu Hộ 2026" competition:
a downward camera finds coloured fire circles, the drone drops five tennis balls on them and
lands on a helipad, all without a pilot. Target hardware: Raspberry Pi 5 8 GB + Hailo-8L 13 TOPS ([ADR-0012](docs/decisions/0012-pi5-8gb-hailo-8l-target.md)), IMX219
camera, ArduPilot flight controller via MAVROS.

> **Status: being rebuilt.** The competition code is imported unchanged under `legacy/`.
> It is being refactored into tested packages with a closed-loop Gazebo + ArduPilot SITL
> simulation and on-device benchmarks. See the
> [design spec](docs/superpowers/specs/2026-10-18-uav-upgrade-design.md); the supplied hardware
> correction is recorded in [ADR-0011](docs/decisions/0011-ai-hat-2-target.md).

## Progress

The [canonical progress tracker](docs/progress.md) records current milestones, owner
constraints, measured evidence, failed attempts, artifact locations and the next work.

| Milestone | State |
|---|---|
| M0 Bootstrap: legacy import, asset release, CI | Done |
| M1 Core: `uav_core` + ROS 2 packages | Done in code: `uav_core`, inference backends, tools, ROS 2 nodes with `colcon test` in CI. Custom accelerator model and HIL integration remain |
| M2 Closed-loop simulation (Gazebo + ArduPilot SITL) | Two fixed-layout development seeds reached referee 200/200 with all five targets and correct landing. Randomized robustness remains open |
| M3 ML experiments on real images | Frozen split and real/synthetic pipeline verified;21/21 E2/E3/E4 training/export/evaluation runs audited. E1 domain and E4 edge studies remain open |
| M4 Edge: INT8 model on the Hailo-8L, benchmarks | Target changed to Hailo-8L (ADR-0012): compile, accuracy check and benchmarks to redo. On the borrowed Hailo-10H the custom UAV HEF executed on Pi; ten-minute NPU/CPU timing, validation accuracy and full recorded-video replay measured. Capture/DDS/actuation latency remains unmeasured |
| M5 Hardware-in-the-loop + Monte Carlo | One actual Pi/Hailo perception-offload mission reached200/200; corrected ball-release physics is under development validation. Full flight stack on Pi,50 randomized sim runs and10 fixed-version HIL runs remain |
| M6 Report and demo | Nine-page interim report with reproducible PDF renderer, architecture, rules and ADRs written; final results and demo pending |

`uav_core` reproduces the legacy `mission.py` command sequence bit-exactly on 10 scripted
scenarios (15,350 steps at100Hz). Local validation on6 November2026: **579 Python tests passed,7 skipped**,95.33% combined line coverage. The rebuilt seven-package ROS workspace recorded171 tests, zero errors/failures and11 skips, including two native Gazebo ball-physics cases. An intermittent mission launch failure from earlier runs remains unresolved.
The suite includes `launch_testing` and perception startup against actual rclpy. See
[completion evidence and open work](docs/progress.md).

Measured evidence:

- **Pi / borrowed AI HAT+ 2 (historical, does not transfer to the Hailo-8L target):** the custom UAV model measured28.05FPS over600s on the Hailo-10H,
  with stage-pipeline latency p50/p95/p99 of35.542/39.859/42.029ms. The CPU reference
  measured1.68FPS over600s; neither run sampled Pi SoC throttling. Whole recorded-video
  replay, including decode/HUD/encode/CSV, measured19.29FPS over4344frames. These are
  separate workloads, excluding camera capture, DDS and physical actuation
  ([scope and records](edge/benchmarks/README.md)).
- **Compilation:** DFC 5.4 produced the custom Hailo-10H HEF successfully in a saved private
  Kaggle batch. Its recovered hash was verified and this exact HEF executed on the Pi's
  driver/runtime/firmware5.1.1 ([execution scope](edge/hailo/DFC54.md)).
- **Simulation:** fixed-layout development seeds 0 and 1 each scored 200/200, in 166.4 and
  266.43 simulated seconds, with five hits, helipad landing and no penalties. Seed1 also
  has retained parse-failure and wall-time-cap attempts. No Monte Carlo success rate is
  established
  ([result and limits](docs/experiments/simulation/2026-10-27-qualifier-200.json)).
- **Training:** the full Kaggle E2/E3/E4 training matrix completed21/21 runs (seven configurations,
  three seeds), each exported to ONNX and evaluated on54 frozen real test frames. All10 subprocess
  stages exited0 and the recovered archive was hash/CRC audited. The measured mean AP50 spans
  0.7617–0.8187 across configurations; combined loss does not beat baseline mean AP50. E1 and
  E4 calibration/quantization/edge acceptance remain open. All actual training runs on Kaggle
  ([results and limits](ml/experiments/domains/2026-11-06-study-results.md)).
- **Colour thresholds:** on 85 held-out real frames, the legacy HSV ranges give 41.8 % of the
  fire circles the right colour; ranges fitted on the other 201 frames give 95.1 %
  ([details](config/README.md)).
- **Legacy models on real images** (frozen test split, 54 frames, 169 instances, 95 %
  bootstrap CIs): the better YOLO11s export reaches mask AP50 0.37 [0.29, 0.45] and AP50-95
  0.23 [0.19, 0.27]; circles are found (AP50 0.58) but helipads mostly are not (0.15). Both
  were trained on synthetic data only, so M3 retrains on real labels
  ([details](ml/experiments/baseline/README.md)).
- **Bugs found by porting** (none was ever observed, because the legacy stack never flew end
  to end): velocity commands sent to MAVROS with the wrong frame (descend would climb),
  mirrored body velocity and yaw from the IMU, masks scaled with letterbox padding, the
  vision altitude computed with the pre-undistortion focal length, and a drop servo that
  never returned to idle. See [ADR-0003](docs/decisions/0003-frame-conventions.md) and the
  commit history.

## Repository map

| Path | Contents |
|---|---|
| `uav_core/` | Perception, estimation, control, mission logic and HUD in pure Python (no ROS), with golden characterisation tests against the legacy code |
| `edge/` | Inference backends behind one interface (ONNX Runtime, Ultralytics, Hailo), `.hef` compiler wrapper, benchmark |
| `tools/` | `uav-calibrate-camera`, `uav-hsv` (fit or tune colour ranges), `uav-run-video` (replay a flight with the HUD) |
| `ros2_ws/src/` | ROS 2 Jazzy packages: `uav_interfaces`, `uav_perception`, `uav_mission`, `uav_hardware`, `uav_sim`, `uav_bringup` |
| `docker/` | Simulation image (Gazebo Harmonic + ArduCopter SITL + the stack) and compose file |
| `ml/` | Frozen data split, evaluation metrics with bootstrap CIs, baseline results |
| `config/` | Field configuration, e.g. HSV ranges fitted on the real frames |
| `legacy/` | Original competition code, byte-for-byte, with its snapshot history ([details](legacy/README.md)) |
| `assets/` | Binary assets (weights, datasets, videos), not in git; only `SHA256SUMS` is tracked |
| `scripts/fetch_assets.sh` | Downloads the assets from the GitHub Release and verifies their checksums |
| `scripts/publish_assets.sh` | Uploads `assets/` to a GitHub Release (maintainers) |
| `docs/config-reference.md` | Every mission config key with default, unit, range and rule source; generated from the schema, a test fails if it drifts |
| `docs/decisions/` | Architecture decision records |
| `docs/architecture.md` | Layers, runtime graph, data flow, timing budget |
| `docs/competition-rules.md` | The rules the autonomous round depends on |
| `docs/simulation.md` | How the closed-loop simulation and its referee work |
| `docs/hil.md` | Hardware-in-the-loop setup (Mac simulates, Pi flies) |
| `docs/progress.md` | Current verification evidence and remaining milestone acceptance work |
| `docs/report/` | Interim technical report source and reproducible PDF renderer |
| `docs/hardware-checklist.md` | The steps that need the drone, in order |
| `docs/superpowers/` | Design spec and implementation plans |

## Development

Needs [uv](https://docs.astral.sh/uv/); it installs Python 3.12 itself.

```bash
uv sync                    # environment with uav_core and the dev tools
uv run pytest --cov        # golden + unit tests, fails below 80 % coverage
uv run lint-imports        # uav_core must not import ROS, torch or ultralytics
uv run pre-commit install  # ruff and file checks on every commit

# ROS 2 packages, in the same container as CI
docker run --rm -v "$PWD":/repo -w /repo ros:jazzy-ros-base scripts/ros_ci.sh

# replay a recorded flight through perception + mission
uv run uav-run-video --weights model.onnx --source flight.mp4 --output hud.mp4 \
    --hsv-calib config/hsv_calib.json
```

## Getting the assets

```bash
scripts/fetch_assets.sh                      # everything (~600 MB)
scripts/fetch_assets.sh dataset-real-286.zip # or just the files you need
```

## License

[Apache-2.0](LICENSE)
