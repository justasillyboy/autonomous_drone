# Procedural synthetic training domain

`uav_ml.synth` provides the procedural domain named in section 10 of the upgrade
design and the E1 study. It is a **new generator** informed by the legacy class
definitions and marker appearance. It neither imports the legacy generator nor
reconstructs the historical training dataset. No training or model performance
result is reported here.

From the repository root, reproduce a small dataset with:

```bash
uv run python -m uav_ml.synth --out .wip/synthetic-smoke --count 2 --first-seed 7
```

This writes seeds 7 and 8 as `images/synthetic_7.png`,
`labels/synthetic_7.txt`, and matching files for seed 8, plus `manifest.json`.
The destination must be absent or empty. Repeating the command against the same
nonempty destination fails, even for an identical seed range. Choose a fresh
destination to reproduce it again. Existing manifests, orphan files and output
from interrupted runs are never silently merged or overwritten. The manifest
is written last; an interrupted run may leave incomplete files for inspection.

The manifest records the generator identifier and version, NumPy/OpenCV versions,
class names, dimensions, first seed, count, and each sample's seed, relative paths
and SHA256 hashes for image and label bytes. No timestamp or absolute output path
enters the manifest. In the same dependency environment, the same seed range
produces identical file bytes. Cross-version byte identity is not guaranteed;
retain the manifest and the repository's dependency lock for reproduction.

## Scene distribution and annotations

Every scene contains exactly five objects, with fixed class IDs:

| Class | ID | Instances per image | Appearance and mask meaning |
|---|---:|---:|---|
| `circle` | 0 | 3 | One each in red, yellow and blue; filled circular masks |
| `semicircle` | 1 | 1 | Filled half disk, random orientation and target colour |
| `H_landing` | 2 | 1 | Gray square pad with a white ring and H; mask covers the entire square surface |

Placement uses five randomly selected, shuffled cells of a 3-by-2 grid. Centres
jitter independently by up to 6% of their cell dimensions. Radii are sampled
uniformly from 22–28% of the shorter cell side and rounded down. The pad has half
side length equal to its radius and rotation sampled uniformly from -45 to 45
degrees. This bounded construction keeps all objects separated and inside the
frame without placement retries. Unsupported canvases fail before rendering:
`make_scene` requires width at least 192 and height at least 128 pixels.

Floor intensity and channel tint, target brightness, pad gray/white levels and a
mild directional lighting gradient vary with the seed. Independent Gaussian
pixel noise has standard deviation 2 before clipping to uint8. The image is BGR.
Lighting and noise are photometric only; they do not move mask boundaries.
Images and full-resolution boolean masks are returned in frozen records with
read-only arrays. Sampling uses a local NumPy generator and leaves the process's
global NumPy and Python random states unchanged.

YOLO-seg labels trace the rendered masks with OpenCV contours. Each line contains
the class ID followed by at least three normalized `(x, y)` vertices in `[0, 1]`.
No contour approximation follows tracing; normalization uses image width and
height, matching `uav_ml.labels.read_label_file`. Every instance is connected and
hole-free, so a single polygon represents its visible mask without losing holes
or detached components. The label reader reconstructs the same raster mask.

Python interfaces:

```python
from pathlib import Path
from uav_ml.synth import make_scene, write_dataset

scene = make_scene(seed=7, width=640, height=480)
image = scene.image  # BGR uint8, shape (480, 640, 3)
instances = scene.instances  # tuple of Instance(class_id, mask)
manifest = write_dataset(Path(".wip/synthetic-python"), count=2, first_seed=7)
```

`write_dataset` and the CLI write 640-by-480 images. Seeds must be nonnegative
integers; count and dimensions must be positive integers. No ROS, torch,
Ultralytics, augmentation package or training process is required.

## Validation and limits

```bash
uv run pytest ml/tests/test_synth.py -q
uv run ruff check ml/src/uav_ml/synth.py ml/tests/test_synth.py
uv run ruff format --check ml/src/uav_ml/synth.py ml/tests/test_synth.py
```

The tests cover deterministic images/masks, RNG isolation, read-only outputs,
nonoverlap, class colours, label-reader mask roundtrips, file hashes, repeat-write
refusal, invalid inputs and a CLI invocation without importing training libraries.

This domain has a deliberately limited distribution: fixed object counts, grid
placement, clean edges, filled semicircles rather than thin or broken TZ arcs,
and no occlusion, clipping, perspective, lens distortion, motion blur, physical
scale model or photographic backgrounds. It does not establish realism or
sim-to-real benefit. Those require the E1 experiments and held-out real data.
Use disjoint seed ranges when combining generated datasets or creating splits;
the writer checks its own destination, not other directories. Seed and hash
provenance must be checked by the consumer when assembling the training domain.
