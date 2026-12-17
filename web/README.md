# Web demos

Static pages, one per feature, linked from `web/index.html` and from the "Chức năng ▾" menu
(`nav.js`) on every page. No build step.

```bash
# from the repository root (pages read data/ and config/ with relative paths)
python3 -m http.server 8765
# open http://localhost:8765/web/
```

| Page | Contents | Data |
|---|---|---|
| `uav-monitor/` | 3D flight replay and live telemetry for the NCKH 2027 pollution UAV | simulated log (`sim.js`) or your own log / live stream; see `uav-monitor/README.md` |
| `fire-ai/` ① | Fire-circle segmentation on the frozen real-286 split, in the browser | real frames, real trained model, real HSV ranges |
| `fire-ai/` ② | Finding fire circles and marking them as GPS checkpoints | simulation |
| `mission/`, `simulation/`, `edge/` | planned | - |

## fire-ai ① - detection on real frames

- Model: Kaggle-trained YOLO11n-seg, `e4_mask_ratio2` seed 2, the best run of the 21-run study
  (`ml/experiments/domains/2026-11-06-study-results.json`: test mask AP50 0.834, circle 0.930,
  H_landing 0.737, mean centre error 1.82 px). The ONNX file is not committed (`*.onnx` is
  gitignored); extract it from the study archive and check the hash:

  ```bash
  mkdir -p web/fire-ai/model
  unzip -p uav-studies-20261104-results.zip runs/e4_mask_ratio2/seed2/weights/best.onnx \
    > web/fire-ai/model/e4_mask_ratio2-seed2.onnx
  shasum -a 256 web/fire-ai/model/e4_mask_ratio2-seed2.onnx
  # 32870290463ed5cfc831e0b647ddf07bddb23ac6b4b75d97ecdeac96a474bd9d
  ```

- Runs with ONNX Runtime Web 1.20.1 (WASM, single thread). The "ms / ảnh" figure is browser
  inference on the viewing machine, not the Pi.
- Post-processing follows `uav_core.perception`: mask → minimum enclosing circle → reject when
  fill ratio < 0.40 → colour = HSV range covering ≥ 25 % of mask pixels, using
  `config/hsv_calib.json`. Frames default to the 54 TEST frames of `ml/configs/splits/real-286.json`
  (`fire-ai/frames.json` is derived from it); val/train frames are labelled as seen by the model.
- Needs `data/real-286/` (gitignored; from `assets/dataset-real-286.zip`).

## fire-ai ② - checkpoint localisation (simulation)

The UAV searches the qualifier layout (`ros2_ws/src/uav_sim/uav_sim/field.py`) or a random layout
at 4 m. Each detection is projected to the ground with the *measured* pose: GPS error as a
slowly drifting bias (Gauss-Markov, τ = 60 s; 95 % radius selectable: 2 cm RTK, 50 cm, 2.5 m),
altitude ±5 cm, yaw ±1°, gimbal ±0.3° (assumed). Sightings are merged as in
`uav_core.mission.sightings.SightingMap` (merge 1.0 m, trusted after 3) with two additions: inverse-
variance weights and a colour vote per spot. Two strategies:

- **Gimbal sweep:** two lanes, gimbal pitching 0-50° to see far ahead; a trusted spot makes the
  UAV fly over it and point the camera straight down; the checkpoint is marked after three
  near-nadir sightings (ray ≤ 12° from vertical), where the projection error is smallest.
- **Nadir only:** three lanes, camera straight down.

The ground projection generalises `ground_position()` (which neglects tilt) to a tilted pinhole
camera. Measured inputs: centre noise 1.45 px (gives the measured 1.82 px mean error), colour
correct 95.1 % (`config/README.md`). Assumed: f = 500 px (config default), 92 % detection per
frame. Because the GPS error is a bias, repeated sightings cannot shrink a checkpoint's 95 %
radius below the GPS error. Checkpoints export as CSV or a QGroundControl `.waypoints` file; the
field origin used for latitude/longitude is a placeholder to replace with the surveyed corner.

Outcome of the 18 settings (3 GPS levels × 2 strategies × 3 layouts) on 17 December 2026, all
simulated: with ±50 cm GPS every run marked 5/5 circles with the right colour, true error
0.07-0.34 m, all inside the reported 95 % radius; gimbal sweep finished in 71-82 s against
109-120 s for nadir-only. With ±2.5 m GPS only 1-4 of 5 were marked, because spots 2.5 m apart
merge. With RTK the 95 % radius (0.02 m) contained the true error in 28 of 30 checkpoints.
