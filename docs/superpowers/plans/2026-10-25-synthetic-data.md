# Synthetic training-domain implementation plan

> **For agentic workers:** Use test-driven development for this independent task. It may run in parallel with simulation integration because it owns only the new synth module, tests and guide.

**Goal:** Restore a reproducible, torch-free procedural synthetic training-data domain required by the approved E1 study.

**Architecture:** Implement a small seeded OpenCV/NumPy renderer behind immutable scene/instance records. Render images and visible instance masks together, then write YOLO-seg polygons and a manifest. This is a new documented generator, not a claim to reproduce the historical training dataset exactly.

**Tech stack:** Python 3.12, NumPy, OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-10-18-uav-upgrade-design.md`, section 10.

## Constraints and interfaces

- Own only `ml/src/uav_ml/synth.py`, `ml/tests/test_synth.py`, `ml/experiments/synthetic/README.md`.
- No legacy imports or edits; read `legacy/vision/dataset.py` only as reference.
- No ROS, torch, new dependencies, global RNG mutation, training runs, git commits or edits to existing ML files.
- Classes stay `circle=0`, `semicircle=1`, `H_landing=2`.
- `make_scene(seed: int, width: int = 640, height: int = 480) -> Scene` returns BGR uint8 image and instances with class id and full-resolution boolean mask.
- `write_dataset(out: Path, count: int, first_seed: int = 0) -> dict` writes `images/synthetic_<seed>.png`, matching `labels/*.txt` and `manifest.json`.
- CLI: `python -m uav_ml.synth --out <dir> --count N [--first-seed K]`.
- Polygons use visible foreground, >=3 vertices and normalized [0,1] coordinates. Avoid object overlap that cannot be represented faithfully; bounded placement must fail clearly rather than loop forever.
- Render circles in red/yellow/blue, semicircles and a recognisable helipad with configurable-through-seed appearance, light/floor tint and mild noise. Keep masks/labels aligned with any image transformations.
- Validate positive image dimensions/count and nonnegative seed; refuse silent overwrite/merge of an existing dataset's manifest or mismatched seed range.

## Review focus

- Same seed gives identical image/masks without modifying global RNG state.
- Every label corresponds to the rendered instance; no empty or invalid polygons.
- File names and manifest prevent train-domain duplicates from being silently merged.
- Small/unsupported canvases fail quickly and clearly.
- A small real invocation writes artifacts that can be read by `uav_ml.labels.read_label_file`.

### Task 1: Renderer and dataset writer

- [ ] Read the spec/reference generator and write focused failing tests for the interfaces above.
- [ ] Run RED, implement the minimal renderer/writer, then run GREEN.
- [ ] Generate a tiny dataset under `.wip/` and inspect its label/mask correspondence.
- [ ] Document exact reproduction command, distribution choices and limitations.
- [ ] Return changed paths and verification evidence to the parent; do not commit or run resource-heavy tasks.
