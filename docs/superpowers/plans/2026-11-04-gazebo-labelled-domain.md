# Native Gazebo-labelled training domain

> **For agentic workers:** Execute inline with TDD. Existing approved project design and the owner's explicit continuous-completion directive authorize this missing M3 deliverable. Preserve the active M5 cohort's immutable image/configuration.

**Goal:** Produce a hash-audited Gazebo RGB/YOLO-seg training domain from native instance masks, with no physical camera and no model-generated labels.
**Architecture:** A standalone static camera scene uses the existing competition-world appearance and Gazebo Sensors8 segmentation-camera dataset saving. Pure Python converts saved BGR label-map PNGs into visible-instance polygons, rejects unrepresentable masks, and emits the existing `uav_ml.domains` manifest contract. A capped CLI captures independent training seeds; it never changes flight/simulation launch defaults.
**Tech stack:** Existing Python3.12/NumPy/OpenCV/XML; Gazebo Harmonic Sensors8. No ROS imports or new dependency in pure conversion code.
**Spec:** `docs/superpowers/specs/2026-10-18-uav-upgrade-design.md` section10/E1; `ml/experiments/domains/README.md`.

## Choices and evidence
Native rendered masks preserve actual visibility and camera alignment. Projecting labels from FC pose would add pose error; pseudo-labels would reuse model mistakes. The native sensor supplies matching RGB/label/colored PNG files from the same capture, so it is the chosen source.
Official references: https://gazebosim.org/api/sensors/8/segmentationcamera_igngazebo.html and https://github.com/gazebosim/gz-sensors/blob/gz-sensors8/src/SegmentationCameraSensor.cc . Saved names: `images/image_0000000.png`, `labels_maps/labels_0000000.png`. In OpenCV BGR label maps, channel0 is semantic label and channels1/2 encode the instance count (`G*256+R`). Use sensor labels1/2/3 for classes circle0/semicircle1/H_landing2, background0.

## Global constraints
- Frozen real train/val/test hashes unchanged; all generated Gazebo images are TRAIN only.
- Use training scene seeds1000+; never derive training labels from M5 evaluation seeds100-149.
- No local/Pi training, model inference for annotation, camera troubleshooting, or changes to active M5 runtime images.
- Run focused pure unit tests only while M5 is active; full suite, rendering/capture and image builds run in a deliberate gap between heavy batches.
- Dataset destination must be absent/empty; write manifest last. Preserve native RGB/maps, source world/config and failed capture attempts.
- Reject holes or multiple visible components for a single YOLO instance rather than silently filling occlusions. Record rejected attempts; no invented labels.
- The RGB/semantic channel contract must be confirmed against an actual native sample before collecting the declared training domain.

## Review focus
- RGB/BGR channel order and 16-bit instance identity must not merge distinct objects of one class.
- Polygon normalization must round-trip to the native mask; clipped/tiny/empty instances handled explicitly.
- Image/map pairing must use exact matching counter, dimensions and source identities; never sorted-zip mismatched captures.
- Existing output data, frozen real data and MC runtime configuration must remain unchanged.
- A dataset manifest appears only after complete capture/label export; failed/incomplete attempts remain discoverable.

### Task1: Native label map conversion and audited export
Files: `ros2_ws/src/uav_sim/uav_sim/dataset.py`, `ros2_ws/src/uav_sim/test/test_dataset.py`.
Interfaces: `label_text(label_map_bgr: np.ndarray) -> str`; `export_sample(rgb_path: Path, map_path: Path, out: Path, name: str) -> dict` returns sample paths/hashes/class counts. Mapping fixed above.
- [x] RED: two same-class instances with ids1/257 remain separate; classes1/2/3 map0/1/2; output polygons rasterize back to the expected masks.
- [x] RED: holes, disconnected instance, wrong dtype/shape, unknown label and mismatched image/map dimensions reject; empty map writes empty label.
- [x] Implement minimal conversion/export with exclusive writes and native provenance hashes; GREEN focused tests.

### Task2: Static training scene and camera
Files: `ros2_ws/src/uav_sim/uav_sim/dataset_world.py`, `ros2_ws/src/uav_sim/test/test_dataset_world.py`.
Interfaces: `write_capture_world(seed: int, out: Path) -> Path` creates standalone SDF, helipad texture, semicircle mesh and metadata; returns world path. Training seeds start1000. Deterministic camera pose includes downward view,2-4.5 m height and seeded lighting/layout,640x480,HFOV1.8,1 Hz instance camera with save enabled.
- [x] RED: same seed gives identical SDF/metadata; no iris/autopilot include; only disc visuals, semicircle and pad have labels1/2/3; sensor save path and dimensions correct; invalid seed/destination rejected.
- [x] Implement world generation separately from flight-world defaults; GREEN focused tests.

### Task3: Capped capture producer and real validation
Files: `ros2_ws/src/uav_sim/uav_sim/capture_dataset.py`, `ros2_ws/src/uav_sim/test/test_capture_dataset.py`, `ml/experiments/domains/README.md`.
Interfaces: `capture_dataset(out: Path, count: int, first_seed: int=1000, max_attempts: int=256) -> dict`; `python -m uav_sim.capture_dataset --out DIR --count128 --first-seed1000 --max-attempts256`.
- [x] RED: controlled external renderer creates correctly paired native files; missing/invalid/timeout captures retained and bounded; no overwrite; manifest finalized only at exact requested count.
- [x] Implement process-group timeout/cleanup and capture-attempt ledger; GREEN focused tests.
- [x] In the heavy-work gap: full Python/lint/import checks; one actual native segmentation sample with visual overlay and channel audit; then collect128 successful training frames within256 declared attempts, preserving all rejected captures.
- [x] Validate through existing `uav_ml.domains` builder with frozen real holdouts; document class coverage, rejected occlusions and provenance. Request independent review and commit verified producer/evidence.

## Measured completion,4 November2026

Source correction commit `f90d635`; full suite579 passed/7 skipped,95.33% coverage;
fixed image38/38 tests including native three-class rendering. Capture128/128 accepted,
zero rejects; all270 polygons decode exactly to native masks. Frozen builder172 TRAIN
(44 real+128 Gazebo),30 VAL,54 TEST; source split hash unchanged. See
`ml/experiments/domains/2026-11-04-gazebo-128.json` and the retained ledger
`output/gazebo-domain-20261104/progress.md`. No local/Pi training or E1 performance claim.

The failed activation/mixed-label/material/cleanup attempts remain preserved. Reviewer
found no Critical/Important defects; inline scene-provenance hashing remains a minor
improvement, mitigated by the complete external artifact/dependency hash snapshot.
