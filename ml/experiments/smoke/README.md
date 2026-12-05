# Training pipeline smoke test

This is a one-epoch integration check, **not** the completed E1-E4 study. It trains 44 real
images, validates on all 30 validation images, exports a 320-pixel ONNX graph and evaluates
that deployed graph on the frozen 54-image test subset. Seeds, resolution, budget and epoch
count differ from the full experiments, so this is not an improvement claim over the
legacy baseline.

Run from the repository root after extracting and verifying the real dataset:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --with ultralytics==8.4.187 --with onnxslim \
    uav-ml-train ml/configs/train/validation_smoke.yaml \
    --dataset data/real-286 --runs runs/validation-smoke
```

The measured run used Python 3.12.15, Ultralytics 8.4.187 and torch 2.14.1 on an Apple M1 Pro
CPU. `pipeline-smoke.json` records its metrics, model hashes and shape. Large checkpoints
remain under the gitignored `runs/` folder. This check found and verified fixes for:

- Relative output paths being prefixed by Ultralytics, making the evaluation miss `best.pt`.
- Two validation labels mixing polygons with tiny box-only rows, which caused Ultralytics
  to reject those entire images. Derived labels now omit non-polygon rows consistently
  with `uav_ml.labels.read_label_file`; `label_policy.json` records each omission, and
  frozen raw images/labels are not changed.
- Evaluating `.pt` at the backend's default 640 pixels while exporting a 320-pixel ONNX
  graph. Training now exports first and evaluates the actual deployment artifact.
