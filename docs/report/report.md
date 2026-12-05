# Autonomous Fire-Fighting UAV

## System implementation and validation report

**Author:** Do Minh Hien  
**Date:** 27 October 2026

**Status:** Interim engineering report. Two complete development qualifiers, target-device measurements and a Kaggle training pipeline are verified; robustness, full studies and HIL remain open.

### Abstract

This project develops an autonomous camera-guided UAV for a fire-fighting competition. A downward camera detects coloured ground targets, the flight controller positions the aircraft for five tennis-ball drops, and the system returns to a helipad. The supplied platform combines a Raspberry Pi 5, AI HAT+ 2 with Hailo-10H and an ArduCopter flight controller through ROS 2 Jazzy and MAVROS. Camera integration is deferred; recorded and simulated inputs support current validation. No physical autonomous flight is established.

The original competition implementation was separated into a ROS-independent mission core, inference backends, data tooling and thin ROS adapters. Characterisation tests preserve the legacy command sequence over ten scripted scenarios. Independent simulation scoring, frozen real-image splits and on-device benchmark tools provide the measurement infrastructure.

Existing measurements identify a substantial domain gap: a synthetic-only YOLO11s model obtains mask AP50 of 0.37 on 54 held-out real frames. Colour calibration improves agreement with a hue-vote reference from 41.8% to 95.1% on a separate colour evaluation. These are different evaluations and must not be combined into an end-to-end success claim.

Two fixed-layout development seeds each achieved an independent referee score of 200/200, in 166.4 and 266.43 simulated seconds, with five distinct hits, helipad landing and no penalties. The custom Hailo model processed 28.05 frames/s in a ten-minute stage benchmark; complete recorded-video replay measured 19.29 frames/s including decode and recording. A saved Kaggle GPU epoch verified audited mixed-domain training, export and frozen-test evaluation. These are distinct measurements, not a robustness rate or completed sim-to-real study.

### Evidence boundaries

| Evidence available | Evidence still required |
|---|---|
| Regression tests and two complete qualifiers | At least 50 randomised simulation attempts |
| Frozen real split and Kaggle pipeline smoke | Full E1-E4 multi-seed experiments |
| Custom UAV Hailo timing and Pi SoC telemetry | Capture-to-command latency and at least 10 HIL runs |
| Recorded Pi replay and colour calibration | Camera integration and independent venue recordings |

---

# 1. Problem and evaluation criteria

The autonomous task is a sequence of perception and control decisions under a match deadline. The aircraft must take off, find and align with fire targets, release five balls, find the helipad and land. A correct software trace alone does not prove that a ball lands inside a target: inertia, wind, timing and perception errors intervene between command generation and impact.

The qualifier field is 24 by 12 m. It contains two red circles of diameter 1.0 m, two yellow circles of diameter 0.6 m and one blue circle of diameter 0.4 m, raised on 0.1 m plinths. The helipad is a 1.5 m square. The implementation summarises relevant competition rules without distributing the organisers' private rulebook.

| Criterion | Acceptance evidence |
|---|---|
| Autonomous completion | Takeoff, all five distinct targets hit, five balls and helipad landing within 300 s |
| Robotics robustness | Independent referee results over at least 50 randomised runs; Wilson 95% interval |
| ML performance | Frozen real test set, declared seeds, mask AP and boundary/geometry metrics |
| Edge performance | At least 20 Hz end to end or a measured explanation; stage latency percentiles |
| HIL | At least 10 runs with perception on the Hailo-10H and transport latency reported separately |
| Reproducibility | Versioned configuration, checked input hashes, per-attempt results and commands |

The independent referee awards qualifier takeoff and landing bonuses of 20 and 30 points. Target scores total 150, giving a maximum of 200 before penalties. It evaluates altitude, field boundaries, gate contacts, ball rest positions and touchdown from ground-truth poses rather than the mission's internal score.

Successful completion and a penalty-free score are separate outcomes. A complete mission can incur penalties; the report therefore presents completion, score distribution and failure taxonomy together. A missing referee result is an infrastructure failure, not an observed zero-point flight. It remains in the completion denominator but is excluded from measured score statistics.

The project targets a public, reproducible portfolio demonstration of robotics, computer vision and edge inference. It does not claim flight certification or real-world fire suppression. No real autonomous flight has been demonstrated in the current evidence set.

---

# 2. Architecture and data contracts

The system separates decision logic from image acquisition and ROS middleware. This makes mission behaviour testable without an accelerator, flight controller or ROS installation, while preserving the same decision code for simulation and the target platform.

| Layer | Responsibility |
|---|---|
| `uav_core` | Immutable configuration, perception geometry, estimation, control, mission phases and HUD |
| `uav_edge` | ONNX, Ultralytics and Hailo inference; shared decoded instance contract |
| `uav_ml` | Frozen splits, dataset assembly, evaluation metrics and training orchestration |
| `uav_tools` | Camera calibration, HSV fitting and recorded-video replay |
| ROS packages | Camera/detections, mission, hardware adapters, simulation and launch descriptions |

The real-flight path is camera -> perception -> detections -> mission -> command -> MAVROS -> ArduCopter. Perception performs undistortion, inference, mask decoding, geometric filtering and colour classification. The mission consumes detections and synchronised sensor snapshots; it never subscribes to images. On the Pi, camera frames remain local to perception rather than crossing DDS.

Detections carry the image capture timestamp. Mission timers use seconds from input stamps, allowing the same state machine to run correctly at variable camera rates and under simulated time. The IMU buffer selects attitude near the capture time. Altitude estimation gives priority to the FC, then filtered time-of-flight data, then vision when its conditions are satisfied.

Commands use body FRD conventions inside the stack: positive vertical velocity means down, and positive yaw rate means clockwise. `uav_core.frames` owns conversion to ROS FLU/ENU conventions. The action adapter publishes a MAVROS PositionTarget with an explicit body frame and velocity/yaw-rate mask. Unit tests check conversion signs; the SITL direction check is the integration release gate.

Mission configuration is validated and immutable. Invalid constraints fail at startup, and a generated schema reference prevents documentation drift. Import contracts enforce that the mission core does not depend on ROS or inference frameworks and that package dependencies point in one direction.

Hardware actions are gated on GUIDED mode. A servo command is a timed pulse with a return to idle. Takeoff requests ArduCopter's navigation takeoff command; the final descent switches to LAND mode so the FC can detect touchdown and disarm.

---

# 3. Behaviour preservation and verification

The legacy mission was a large combined perception-and-control module. Before changing its structure, scripted scenes recorded command sequences covering complete missions, target loss, range spikes, attitude gating, time limits, geofencing and a moving final-round target. The port is checked against ten golden traces totalling 15,350 steps at 100 Hz.

The golden tests provide a behaviour-preservation baseline, not a physics model. Their detections and sensor sequences are controlled inputs. Deliberate changes to mission behaviour require an explicit rationale and golden update; none of the current integration fixes changes these traces.

| Verification layer | What it can establish | What it cannot establish |
|---|---|---|
| Core unit/property tests | Geometry, estimators, timing, scoring and frame conversion contracts | FC acceptance or physical stability |
| Golden characterisation | Legacy command compatibility in scripted scenarios | Real perception or flight success |
| ROS node tests | Construction, topics, message conversion and watchdog behaviour | Full aircraft dynamics |
| SITL direction check | Observed vertical, lateral and yaw directions through MAVROS | Full mission completion |
| Independent closed-loop referee | Actual simulated takeoff, impacts and touchdown | Real sensor and actuator performance |
| Pi/Hailo HIL | Target-device timing and integration | Real autonomous flight |

On 27 October, the Python suite passed 486 tests with four skips and 95.61% combined line coverage. The latest full ROS run recorded 113 tests, zero failures and eight skips. An earlier mission launch test intermittently failed to observe a drop; five isolated probes passed, but its root cause is not established. Diagnostic assertions retain observations on recurrence. Passing retries are not presented as a diagnosed fix.

Validation commands are `uv run pytest --cov`, `uv run ruff check .`, `uv run ruff format --check .` and `uv run lint-imports`. ROS build and test use the `ros:jazzy-ros-base` container and `scripts/ros_ci.sh`. Coverage excludes ROS node shells, which require explicit node-level checks; a high pure-Python percentage cannot substitute for those checks.

An independent read-only review inspected the implementation changes, result accounting, source-directory safety, colcon discovery and Docker inputs. It found an optional malformed-score case that could stop report aggregation. Regression cases for a string, infinity and a Boolean score reproduced the issue before validation was tightened.

---

# 4. Real-image data and baseline results

The available real dataset has 286 labelled images from a sequence of 300 frames. Only 14 of those 300 are unlabelled, so a substantial data increase requires new recordings. The frame sequence appears to come from one recording; the current split uses time blocks with buffers rather than random adjacent frames.

| Partition | Images | Use |
|---|---|---|
| Train | 178 | Model fitting and declared real-label budgets |
| Validation | 30 | Training selection and tuning |
| Test | 54 | Frozen final evaluation |
| Buffer | 24 | Separation between temporal partitions |

The committed manifest records image and label SHA256 values. The real archive checksum and all frozen subset files were verified during the continuation. A real dataset rebuild from 100% to 25% produced exactly 178 then 44 training images, while retaining 30 validation and 54 test images. Previously, obsolete training files remained in the output folder and silently defeated reduced-label experiments.

Derived segmentation labels omit tiny box-only rows from two validation files, matching the evaluator's polygon-only policy without modifying raw files. Evaluation uses the exported graph's actual input size. Audited extra domains enter TRAIN only, with hash checks and frozen-holdout leakage rejection before framework import. Every summary records actual real, synthetic and Gazebo membership counts.

The existing synthetic-only ONNX baselines were evaluated on the frozen test set of 54 frames and 169 labelled instances. Intervals below use 1,000 bootstrap resamples of frames and are approximate 95% confidence intervals. There are no semicircles in this test subset.

| ONNX export | Mask AP50 | Mask AP50-95 | Circle AP50 | Helipad AP50 |
|---|---|---|---|---|
| YOLO11s, 11 April | 0.37 [0.29, 0.45] | 0.23 [0.19, 0.27] | 0.58 | 0.15 |
| YOLO11s, 24 April | 0.29 [0.24, 0.37] | 0.22 [0.19, 0.26] | 0.53 | 0.05 |

Boundary F1 at 2 px is 0.74 [0.68, 0.80] for the 11 April export and 0.72 [0.66, 0.76] for 24 April. Geometry statistics apply only to matched detections: they do not account for missed circles or helipads. The weak helipad AP makes autonomous landing a known perception risk even when circles are detected.

Colour calibration is evaluated separately. Ranges fitted on the first 201 frames improve colour agreement on the last 85 from 41.8% to 95.1%. The colour reference is a hue vote with a visual spot-check, not human colour annotation. This split differs from the frozen ML split, so the colour result is not a test-set detector metric.

A private saved Kaggle version (362841144) trained one nano-model epoch on Tesla T4: 44 real plus two generated images, 30 frozen validation and 54 frozen test images. Train/export/evaluate took 43.328 s; the complete Kaggle run took 81.3 s. Downloaded hashes and ONNX checker passed. Test AP50 was 0.3944 [0.3324, 0.4870], AP50-95 0.2768 [0.2333, 0.3348]. Existing synthetic-initialized weights and one seed make this a pipeline smoke, not a controlled improvement comparison. All new actual training runs on Kaggle; none runs on the laptop or Pi.

---

# 5. Simulation integrity and integration findings

Gazebo Harmonic provides the field, rigid-body dynamics and distorted downward camera. ArduCopter SITL flies the aircraft through the ArduPilot JSON plugin. ROS-Gazebo bridges provide clock, camera and ground-truth poses; MAVROS exposes FC telemetry and actions. The same perception, mission and action nodes are intended to run in simulation and on the Pi.

Scenario seeds determine lighting, floor tint, wind and sensor-noise settings. Qualifier targets can use the fixed published layout or a random layout. Final-round F2 motion is generated independently from the mission. The referee observes ball motion and scores a ball only when it comes to rest in a target.

Earlier failed runs exposed startup and accounting defects: a perception method overrode ROS's node handle, an absent range sensor blocked ARM, and smoke gates accepted incomplete missions. These were corrected without bypassing pre-arm checks. Fresh output directories and explicit attempt manifests prevent stale results or missing attempts from disappearing.

| Mission finding | Cause | Correction |
|---|---|---|
| Targets outside initial camera footprint | No translational coverage route | Opt-in finite search using fresh FC pose anchored at ARM |
| False release between same-colour circles | Smoothing blended different target identities | Track raw-instance association separately; reset on disjoint reacquisition |
| Small-target misses | Fixed 25 px gate exceeded target radius | Radial impact gate capped at half the tracked radius |
| Return/landing oscillation | Completed home return was not latched | Preserve home-return completion through landing acquisition |

The resulting development seed0 run, mission source 1d2e194, scored 200/200 in 166.4 simulated seconds. All five targets were hit, all five balls scored, touchdown was on the helipad and penalties were zero. The mission's last internal report was 170; the independent referee's final 200 is the outcome used here. Raw and debug videos decode through their final frames; capture timestamps, rather than nominal 5 FPS playback, establish timing.

Seed1 first failed to load because sunlight power 1.07 was encoded as an out-of-range RGBA colour. Separate SDF intensity fixes the encoding, with 50 native colour-only parser checks passing. The next attempt hit F1/F2 but reached a 2400 s wall cap without final referee JSON; its last explicit probe was searching at 219.14 match seconds. Both incomplete attempts are retained. A third recorded attempt with a 4800 s wall cap completed at 266.43 match seconds, scoring 200/200 with all five targets and correct landing. Its mission gate passed and both videos decode to the final frame. This is a development follow-up, not a Monte Carlo success rate.

The simulated rangefinder is currently unavailable. This limitation does not justify bypassing FC arming checks or claiming ToF validation. The FC altitude path remains primary; ToF filtering has separate scripted tests and needs a wired simulator sensor or hardware measurement for integration validation.

The simulation's exit-after-result option terminates launch on final scoring. A wall timeout without a fresh valid final result is incomplete, never a success. Kill-after limits bound shutdown; touchdown time is retained independently of report-writing time. Ground truth is confined to simulation helpers and scoring, not the coverage controller.

---

# 6. Target-device measurements

The supplied device is Raspberry Pi 5 with AI HAT+ 2 / Hailo-10H (ADR-0011). Driver, runtime and firmware 5.1.1 were verified after reboot. DFC 5.4 on private Kaggle produced the custom UAV HEF; its recovered SHA256 matched and the exact file executed on the unchanged Pi runtime. This is evidence for this HEF, not every output from that compiler version.

| Workload | Measured throughput | Total p50 / p95 / p99 (ms) |
|---|---|---|
| Custom Hailo HEF, 600 s / 16800 frames | 28.05 FPS | 35.542 / 39.859 / 42.029 |
| ONNX CPU, 600 s / 997 frames | 1.68 FPS | 590.910 / 684.492 / 735.934 |
| Recorded HEF replay, 4344 frames | 19.29 FPS | Not measured for this workload |

The timed-stage runs repeat ten frozen TRAIN images and exclude camera capture, undistortion, DDS and actuation. The measured throughput ratio is 16.7x. Hailo inference-only latency is 24.585 / 28.045 / 29.750 ms. The limited scene mix has little postprocessing work; these values cannot stand for capture-to-command latency.

NPU CPU use was 43.8%; 61 Pi SoC samples ranged from 63.35 to 67.20 C, all with throttling flags 0x0. The CPU reference used 229.1% CPU and reached 74.90 C without sampled throttling. These are Pi SoC temperatures, not Hailo chip temperatures. An unrelated vision service remained running on the shared host.

The separate 4344-frame recorded replay took 225.222 s including read, HUD, video encoding and CSV. Every output row was finite and the final frame decoded. A later 172-frame simulated-camera replay verified calibrated input, corrected drop gating and clean native-backend teardown on the Pi. Neither replay provides FC feedback or physical ball impacts.

On 30 frozen validation images with 106 instances, the INT8 HEF had AP50 0.2817 [0.2181, 0.4158], versus ONNX CPU 0.2416 [0.1970, 0.3598]. Wide overlapping intervals and only three semicircles prevent a quantization-improvement claim. This validation comparison differs from the 54-image test evaluation. Controlled E3/E4 studies and closed-loop HIL remain open.

---

# 7. Remaining experiments and measurement protocol

The remaining experiments must be run before the project can support its intended robotics, ML and edge claims. Implemented tooling is a prerequisite; rows below remain unmeasured until raw artifacts exist.

| Study | Controlled comparison | Required outputs |
|---|---|---|
| E1: label budget / sim-to-real | Synthetic, Gazebo and mixed domains with 0/25/50/100% real labels; pretrain/fine-tune | Frozen-test metrics, seeds, intervals, label-count curves |
| E2: segmentation loss | Baseline, boundary, Dice and combined losses, three seeds | Mean/std by seed, boundary and geometry metrics, negative results |
| E3: model trade-off | YOLO11n/s-seg and YOLOv8n-seg; any extra model only if it compiles | Accuracy, compilation status and measured latency Pareto comparison |
| E4: edge assumptions | Real vs synthetic INT8 calibration; mask ratio 4 vs 2 | Accuracy change, device latency and bandwidth measurements |
| Robotics Monte Carlo | At least 50 seeded Gazebo/SITL matches | Every attempt, completion interval, scores, failure taxonomy |
| HIL | At least 10 matches with Pi/Hailo perception | Completion evidence and transport/device latency split |

For simulation, run the direction check first. Run batches only after one complete qualifier produces a valid referee JSON. `scripts/run_monte_carlo.sh 50 qualifier 0` allocates a new batch directory and writes an attempt manifest before launching matches. Keep logs, result JSON and the generated report together. Infrastructure failures remain visible and must not be silently retried out of the denominator.

For further edge measurements, compile on supported x86 Linux with the Hailo Dataflow Compiler wheel, calibrating only on the declared training data. Match the container runtime to the Pi driver and retain HEF provenance. Extend the measured stage/thermal references to capture-to-command latency. Mac timings are not Pi or Hailo timings.

For HIL, Gazebo/SITL run on the Mac while MAVROS, perception, mission and action run on the Pi. Compressed camera transport crosses Ethernet. Capture-to-command latency and JPEG/transport costs must be reported separately; otherwise an avoidable network cost could be misattributed to the accelerator.

Model selection and tuning use the training and validation partitions. Report test results with all seeds and failed experiments. The small, temporally related real dataset limits generalisation; bootstrap uncertainty does not replace diversity across independent recordings.

---

# 8. Reproduction, limitations and completion status

The repository is the source of configuration, code, split manifests and small measurement records. Large binary inputs are stored in the asset release and verified against `assets/SHA256SUMS`. The approved design, ADRs and command-level guides explain decisions and reproduction details.

### Reproduction sequence

1. Synchronise Python packages with `uv sync --locked` and fetch required binary assets.
2. Run lint, import contracts and the coverage suite; run ROS build/tests in the documented container.
3. Verify the real split before building any label-budget dataset.
4. Build the simulation image; validate the world and movement directions before a full match.
5. Retain the first complete qualifier result, then execute the declared Monte Carlo batch.
6. Train E1-E3 on Kaggle with declared seeds; evaluate and compile/measure E4 on the target device.
7. Execute HIL, record a demo and update this report with measured outcomes.

### Current limitations

Two complete development qualifiers are established, but no autonomous success rate is established. Seed1 also exposed startup and wall-budget failures, retained alongside its successful recorded follow-up. Fifty randomized completed attempts and ten HIL attempts remain outstanding. A high unit-test coverage percentage must not be described as mission success.

The detector baselines are synthetic-only and have low helipad recall. The real evaluation set is small and comes from a temporally related recording. Colour labels are inferred rather than independently annotated. Generalisation to a different venue, camera exposure or lighting remains unmeasured.

Custom Hailo throughput, Pi SoC telemetry and recorded replay are measured; closed-loop HIL latency is not. The ROS-container Python/runtime integration still needs verification. USB camera acquisition is deferred at the owner's direction, and no FC or physical actuator was connected to replay workloads. No physical-flight readiness claim follows from these results.

### Sources and artifacts

Design and contracts: `docs/superpowers/specs/2026-10-18-uav-upgrade-design.md`, `docs/architecture.md` and `docs/decisions/`. Current command evidence and open work: `docs/progress.md`.

ML and colour measurements: `ml/experiments/baseline/`, `ml/experiments/domains/2026-10-27-kaggle-pipeline-smoke.json` and `config/README.md`. Frozen membership: `ml/configs/splits/real-286.json`.

Qualifier and incomplete attempts: `docs/experiments/simulation/`. Device timing and replay: `edge/benchmarks/` and `docs/experiments/video/`. Reproduction protocols: `docs/simulation.md` and `docs/hil.md`.

