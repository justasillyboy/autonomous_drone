# Benchmarks

`uav-edge-bench` times each stage of the perception + mission loop: preprocess (letterbox),
inference, postprocess (decode, NMS, masks), detect (geometry, colour, filters) and the
mission step, and reports p50 / p95 / p99.

## Reference: Mac CPU (not the target hardware)

Apple M1 Pro, ONNX Runtime CPU provider, 200 real 800x600 frames after 10 warm-up frames
(`results/mac-m1-cpu_*.json`):

| Model | Inference p50 / p95 | Everything else (p50) | Total p50 | FPS |
|---|---|---|---|---|
| YOLO11s-seg @ 416 | 70 / 119 ms | 1.6 ms | 72 ms | 12.7 |
| YOLO11s-seg @ 640 | 153 / 179 ms | 2.5 ms | 156 ms | 6.4 |

Inference is 97-98 % of the loop. Decoding, geometry, colour and the mission step together
take about 1-2 ms on that Mac. The Pi CPU costs and the complete Hailo-10H pipeline
need their own measurements before assessing the 20 Hz target. The legacy README's
"~2 ms inference" was never measured; the Pi 5 + Hailo-10H numbers replace it in M4.

## To measure on the Pi 5 (M4)

See `edge/hailo/README.md`: Hailo INT8 vs. ONNX on the Pi's CPU, the 10-minute thermal run,
and YOLO11n vs. YOLO11s vs. YOLOv8n (experiment E3).

## AI HAT+ 2 setup smoke (25 October 2026)

The host driver/runtime/firmware now identify Hailo-10H 5.1.1 after reboot. The packaged
YOLOv5n segmentation HEF completed 3 warmup + 32 measured InferModel calls with finite
outputs. [Smoke JSON](pi5-hailo10h-setup-smoke.json) and [setup guide](../hailo/SETUP.md)
record its scope, versions, CLI limitations and reproduction. Its generic model timing
is not the UAV pipeline performance or a ten-minute thermal result.

## Pi 5 CPU baseline (25 October 2026)

The current legacy YOLO11s segmentation ONNX ran on the Pi CPU with ONNX Runtime 1.31.0:
10 warmup frames and 100 measured frames, repeatedly drawn from 10 frozen real training
images. [Measurement JSON](pi5-cpu-100frames.json) includes input/model/wheel hashes,
software versions, stage percentiles and all thermal samples.

| Stage | p50 / p95 / p99 (ms) |
|---|---|
| Preprocess | 3.947 / 9.897 / 10.829 |
| Inference | 593.264 / 737.096 / 770.170 |
| Postprocess | 0.170 / 1.330 / 4.355 |
| Geometry/colour detection | 0.005 / 0.011 / 0.019 |
| Mission step | 0.111 / 0.263 / 1.862 |
| Total timed stages | 597.497 / 746.588 / 778.280 |

Observed rate: **1.65 FPS**. CPU use: 229.6% (one fully busy core is 100%). SoC samples ranged
69.95–73.25°C; all sampled throttling flags were 0x0 during this short run. This short
baseline excludes capture, undistortion, ROS/DDS and physical control. Its limited scene
mix is recorded; it is not a sustained thermal, flight or model-accuracy evaluation.
The generic Hailo smoke uses a different model and inputs, so these timings do not form
an accelerator speedup comparison.

Reproduction on the prepared Pi:

```bash
cd ~/uav-validation/2026-10-25
venv/bin/uav-edge-bench --weights yolo11s-seg_synth_export-2026-04-24.onnx \
    --source cpu-frames --frames 100 --warmup 10 --out pi5-cpu-100frames.json
```

## Sustained Pi CPU reference (26 October 2026)

[600-second measurement](pi5-cpu-600s.json) uses the same model and ten frozen training
images, verified again by hash. The run budget includes ten warmup frames; **997 measured
frames** remain. Versions: Python 3.13.5, ONNX Runtime 1.31.0, NumPy 2.2.4, OpenCV 4.14.0.

| Stage | p50 / p95 / p99 (ms) |
|---|---|
| Preprocess | 3.692 / 9.907 / 13.153 |
| Inference | 585.817 / 677.763 / 729.812 |
| Postprocess | 0.171 / 0.377 / 4.309 |
| Geometry/colour detection | 0.005 / 0.011 / 0.018 |
| Mission step | 0.113 / 0.260 / 4.150 |
| Total timed stages | 590.910 / 684.492 / 735.934 |

Measured **1.68 FPS**, CPU use 229.1%. The 61 SoC samples span 0.8–600.1 seconds;
temperatures range 69.95–74.90°C and all sampled throttling flags are `0x0`. Sampling is
about ten seconds apart. The limited scene mix yields little postprocessing work. Capture,
undistortion, ROS/DDS and physical control are excluded. This is a sustained CPU reference;
the generic Hailo smoke still cannot be used to calculate a custom-model accelerator speedup.

```bash
~/uav-validation/2026-10-25/venv/bin/python -m uav_edge.bench \
    --weights ~/uav-validation/2026-10-25/yolo11s-seg_synth_export-2026-04-24.onnx \
    --source ~/uav-validation/2026-10-25/cpu-frames --duration 600 --warmup 10 \
    --out ~/uav-validation/2026-10-26/pi5-cpu-thermal-600s.json
```

## Legacy Nano CPU comparison (26 October 2026)

The existing Nano checkpoint was exported to static ONNX at 416/opset 17 and checked
with ONNX checker and the project backend. Its [100-frame measurement](pi5-nano-cpu-100frames.json)
uses the same ten frozen training images, warmup count and Pi validation environment.

| Legacy model | Measured frames | Total p50 / p95 / p99 (ms) | FPS |
|---|---|---|---|
| YOLO11s 04-24 | 100 | 597.497 / 746.588 / 778.280 | 1.65 |
| YOLO11n 04-14 | 100 | 247.693 / 335.903 / 369.205 | 3.86 |

The checkpoints came from different historical training runs. This is a legacy-model CPU
reference, not the controlled architecture/seed experiment E3. Nano's shorter run is not a
thermal stability result. Its [frozen-validation accuracy and export provenance](../../ml/experiments/baseline/README.md)
are recorded separately. Custom-model NPU measurements are recorded below.


## Custom UAV Hailo-10H result (26 October 2026)

The recovered DFC 5.4 HEF executed on unchanged host HailoRT/driver/firmware 5.1.1.
This establishes compatibility of this exact HEF, rather than all compiler outputs.
[100-frame run](pi5-hailo10h-100frames.json) and
[600-second run](pi5-hailo10h-600s.json) retain commands, hashes and telemetry.

| Backend | Measured frames | FPS | Total p50 / p95 / p99 (ms) | CPU |
|---|---:|---:|---|---:|
| ONNX CPU, 600 s | 997 | 1.68 | 590.910 / 684.492 / 735.934 | 229.1% |
| Custom HEF, 100 frames | 100 | 28.60 | 34.985 / 38.880 / 40.422 | 43.5% |
| Custom HEF, 600 s | 16800 | 28.05 | 35.542 / 39.859 / 42.029 | 43.8% |

The sustained runs repeat the same ten frozen TRAIN images using the same stage timer.
The measured stage throughput ratio is 16.7x; capture, undistortion, DDS and actuation are
excluded. The NPU inference-only p50/p95/p99 is 24.585/28.045/29.750 ms. Pi SoC telemetry
has 61 samples, 63.35–67.20°C and all flags `0x0`; it is not Hailo silicon temperature.
The scene mix has little detection work. A separate full recorded-video replay processes
4344 more varied frames with HUD/video encoding; its wall time is not this benchmark.

Validation accuracy and uncertainty are in the [baseline report](../../ml/experiments/baseline/README.md).
Recorded video, software decisions and limitations are in
[replay evidence](../../docs/experiments/video/2026-10-26-output8-npu.json).
