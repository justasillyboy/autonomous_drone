# Preserve UAV velocity at simulated ball release

Owner instruction: continue to project completion; use Gazebo images, with no physical camera prerequisite. Execute inline on the existing branch, preserving the user's `.vscode/` and all experimental attempts.

## Evidence and design

The drop gate predicts horizontal ballistic drift, but `ball_dropper_node` only supplies a spawn position. `ball_sdf` supplies no initial velocity. Seed101's resting positions remain almost directly below release, including two misses. This establishes a simulator mismatch, not the sole cause of the misses; commanded versus actual UAV speed remains a separate question.

Add a small Gazebo8 system to each ball. Read the releasing UAV canonical link's actual velocity at the release point, including angular velocity, using the physics engine's link state. Convert that world vector to the ball frame, set it once, then remove the velocity command on the following update so gravity, bounce and rolling remain free. Wait one physics update after enabling source velocity reporting. Explicitly set the spawn quaternion to identity. Do not change the mission controller in this correction.

Primary API: gz-sim8 `Link.hh`, `Link.cc`, and `systems/physics/Physics.cc` in https://github.com/gazebosim/gz-sim. `SetLinearVelocity` uses the link frame; Physics clears the command value to zero but leaves the component present, so explicit removal is essential.

## Work and acceptance

- [x] Finish the currently running preliminary HIL attempt naturally, stop only advancement, and retain unstarted attempts as deferred rather than failures. Preserve original declarations and all observed outcomes.
- [x] Write native Gazebo regression tests before implementation: translating source, rotated ball, angular velocity at an offset, source changes after release, and vertical free fall. Observe failure with the original ball physics.
- [x] Implement and package the one-shot inheritance system, wire it into ball SDF and the simulation image.
- [x] Verify actual physics against analytical positions, plus existing Python and ROS tests. Review the change independently before declaring the correction complete.
- [ ] Run a separate development mission with the corrected plant. Investigate residual misses without conflating plant and controller changes.
- [ ] Declare a fresh, fixed-version main HIL/MC cohort before any of its outcomes; retain the preliminary cohort separately in reporting.

Heavy builds, rendering and simulation run sequentially. Native label rendering validation and the 128-frame Gazebo training domain were completed on 4 November; see the canonical tracker. Training runs only on Kaggle. Existing Pi inference service and unrelated traffic-flow/Hailo host packages remain untouched.

## 6 November continuation

SSH restored by explicit owner instruction. Corrected image `uav-sim:ball-physics-20261106` built seven packages; ROS171 tests, zero errors/failures,11 skips; two native trajectories pass. Python579 passed/7 skipped,95.33% coverage. Independent review found no Critical/Important issues; optional dynamic-insertion native regression deferred. `scripts/ros_ci.sh` now supplies the test-only label reader after actual ROS collection exposed the missing package. All failed infrastructure attempts are retained in `output/resume-20261106/`.

Separate randomized development seed101 completed50/200, mission gate failed through actual Pi/Hailo, with extra ground-truth recording to check dynamic ball insertion/free flight. No main reliability cohort has started and no complete corrected-plant mission is claimed yet. Development protocol and exact image/source/instrumentation hashes were recorded before launch in `output/resume-20261106/development-protocol.json`.

Live diagnostic: first ball still rolls at0.197 m/s after19.38 simulated seconds; second at0.089 m/s after8.60 s. Native free-flight tests do not establish post-contact settling. Investigate rolling/contact dissipation before reliability acceptance; retain current development mission unchanged. No main cohort declared.

Development follow-up: process exits0, five ball spawns, correct landing, no targets hit. Initial surface-arrival misses on F1/F3 and persistent rolling on F2/F4/F5 require separate investigation. Retain the failed development result and defer main reliability declaration. Full evidence: `docs/experiments/hil/2026-11-06-corrected-plant-development.json`.
