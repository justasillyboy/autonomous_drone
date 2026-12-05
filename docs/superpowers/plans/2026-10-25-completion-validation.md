# Completion validation implementation plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task by task. The owner requested continuous execution in the existing project directory.

**Goal:** Remove verified integration blockers and make simulation and ML evidence reproducible before running the remaining milestone measurements.

**Architecture:** Keep the approved ROS 2 Jazzy / Gazebo Harmonic / ArduPilot architecture. Fix defects at their existing boundaries, with regression tests that exercise observable behavior. Preserve the mission goldens.

**Tech Stack:** Python 3.12, pytest, ROS 2 launch_testing, Bash, ONNX Runtime.

**Spec:** `docs/superpowers/specs/2026-10-18-uav-upgrade-design.md` (approved 2026-10-18).

## Global constraints

- Work inside the original project folder, on a separate branch.
- English source, documentation and measurements; no changes to `legacy/`.
- Frame conversions remain in `uav_core.frames`; configuration remains immutable.
- No unmeasured flight, training or hardware claims; record external blockers explicitly.
- Keep the user's untracked `.vscode/` files untouched.

## Review focus

- A ROS subclass must preserve the inherited node handle during construction and image processing.
- A stale result must never turn a failed simulation invocation into a successful run.
- A match with no takeoff, incomplete drops or an invalid landing must fail the smoke gate.
- Missing Monte Carlo attempts must remain visible rather than inflate the success rate.
- Rebuilding an ML label budget must not retain images from a larger budget or trust changed frozen data.

### Task 1: Repair perception startup

**Files:** `ros2_ws/src/uav_perception/uav_perception/perception_node.py`, `ros2_ws/src/uav_perception/test/test_perception_node.py`.

**Interface:** Camera callbacks process a frame and publish detections with its capture stamp while preserving `rclpy.node.Node.handle`.

- [ ] Add and run a failing constructor/image regression test, using the real ROS node when ROS is installed.
- [ ] Rename the frame-processing method and all callers; do not override `Node.handle`.
- [ ] Verify the pure suite and add the ROS regression to colcon discovery.

### Task 2: Make simulation gates and Monte Carlo evidence trustworthy

**Files:** `scripts/sim_smoke.sh`, `scripts/run_monte_carlo.sh`, `ros2_ws/src/uav_sim/uav_sim/report.py`, simulation tests.

**Interface:** A smoke run exits nonzero for infrastructure or mission failure. Monte Carlo reports every requested attempt, including runs with no referee JSON.

- [ ] Reproduce false-success/stale-result cases using executable shell tests with a controlled Docker command.
- [ ] Fix phase status handling and validate a completed referee mission; preserve diagnostic logs.
- [ ] Record per-attempt execution outcomes and include missing results in report denominators and failure taxonomy.
- [ ] Run targeted tests and shell syntax checks.

### Task 3: Preserve frozen ML experiments during rebuilds

**Files:** `ml/src/uav_ml/build_dataset.py`, `ml/tests/test_ml.py`.

**Interface:** `build(dataset, split_path, out, train_fraction)` creates exactly the requested split with checked hashes, independent of previous output contents.

- [ ] Write failing tests for shrinking the training budget and mutated frozen inputs.
- [ ] Validate all input pairs before writing; remove obsolete generated split files without touching source data.
- [ ] Verify the real frozen dataset and run targeted tests.

### Task 4: Execute validation and record milestone evidence

**Files:** `README.md`, `docs/simulation.md`, `docs/progress.md` and measured results where appropriate.

- [ ] Run ruff, import contracts and the full coverage suite.
- [ ] Attempt ROS build/tests and the closed-loop smoke run where the environment supports them; investigate observed failures.
- [ ] Record exact commands, measured results and remaining GPU/Hailo/environment dependencies.
- [ ] Obtain a fresh code review, fix important findings and verify again before claiming completion.

## Initial evidence

- Baseline: 287 passed, 1 skipped; combined Python coverage 97.97%; lint and all three import contracts passed.
- GitHub simulation run `40113458330` failed at commit `290ade9`: perception startup raises `TypeError: 'method' object does not support the context manager protocol`; no direction-check result and a referee score of zero.
- Docker's local engine socket times out. Its previous VM log reports an aborted ext4 journal and a read-only remount after an I/O error; host free space is about 8.8 GiB. Do not reset Docker data or delete unrelated files.
