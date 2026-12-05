# Baseline: the legacy models on the frozen real test split

```bash
uv run uav-ml-eval --weights assets/<model>.onnx --dataset <unzipped dataset-real-286> \
    --split ml/configs/splits/real-286.json --subset test --conf 0.25 --out <model>.json
```

Test split: 54 frames, 169 labelled instances (no semicircle in this subset). Values with
95 % bootstrap confidence intervals over frames (1000 resamples).

| Model | Mask AP50 | Mask AP50-95 | AP50 circle | AP50 H_landing | Boundary F1 (2 px) |
|---|---|---|---|---|---|
| `yolo11s-seg_synth_export-2026-04-11.onnx` | 0.37 [0.29, 0.45] | 0.23 [0.19, 0.27] | 0.58 | 0.15 | 0.74 [0.68, 0.80] |
| `yolo11s-seg_synth_export-2026-04-24.onnx` | 0.29 [0.24, 0.37] | 0.22 [0.19, 0.26] | 0.53 | 0.05 | 0.72 [0.66, 0.76] |

Both were trained on synthetic images only (defect D10). They find many fire circles but
almost never the helipad, which looks nothing like the synthetic one; landing on it is
worth 30 points. These are the numbers a model trained on the 178 real training frames has
to beat. An earlier note claimed "at most 0.03 on real frames": that came from the first
four frames only (camera close to the floor) and was wrong as a general statement.

The JSON files hold every metric, including circularity of the predicted circle masks and
centre and radius errors against the labelled circles (the radius error is the relative
error of the vision altitude).

When a circle is found, its geometry is good: on the matched circles of the 04-11 export the
centre is off by 1.4 px on average and the radius by +0.8 % [0.2 %, 1.4 %], so the vision
altitude `Z = f D / (2 r)` would read about 0.8 % low (2.6 cm at the 3.25 m drop height).
Detection, not geometry, is what needs fixing.

## Pi CPU reference for the Hailo comparison (26 October 2026)

The 04-24 ONNX was evaluated on the Raspberry Pi 5 with the existing evaluator and
the frozen **validation** partition: 30 images and 106 accepted instances, confidence
0.25, 1000 frame bootstrap resamples (seed 0). All frozen image/label hashes and the
ONNX hash were verified before execution.

[Raw report](pi5-onnx-val-20261026.json) and
[command/provenance](pi5-onnx-val-20261026.meta.json) retain the result. Mask AP50 is
0.2416 [0.1970, 0.3598], AP50-95 is 0.1446 [0.1169, 0.2075], with class AP50 circle
0.5733, H_landing 0.1515 and semicircle 0.0 (only three accepted semicircle instances).
This is the CPU reference for comparing the same frozen validation inputs with HEF.

The earlier table uses the **test** partition and two present classes; this validation
report includes three classes. Cross-split score differences are not a hardware effect.
These measurements do not establish NPU accuracy, latency, camera capture or flight safety.

The existing Nano checkpoint was also exported and evaluated on exactly those 30 validation
images and 106 accepted instances. [Nano report](pi5-nano-onnx-val-20261026.json),
[provenance](pi5-nano-onnx-val-20261026.meta.json) and
[export record](nano-export-20261026.json) preserve the commands and hashes. Nano mask AP50
is 0.2302 [0.1845, 0.3323], AP50-95 is 0.1740 [0.1401, 0.2470]; class AP50 is circle
0.6758, H_landing 0.0149, semicircle 0.0. There are only three accepted semicircle instances.
The [Pi CPU timing comparison](../../../edge/benchmarks/README.md) uses repeated training
frames independently of this accuracy evaluation. These differently trained legacy weights
do not replace a controlled multi-seed architecture study.


## Actual Hailo-10H validation comparison (26 October 2026)

[HEF result](pi5-hailo10h-val-20261026.json) and
[provenance](pi5-hailo10h-val-20261026.meta.json) use the identical frozen validation
partition, confidence 0.25 and 1000 frame bootstrap resamples. The HEF derives from the
04-24 ONNX and ran on the owner's Pi AI HAT+ 2 with runtime 5.1.1.

| Backend | Mask AP50 [95% CI] | Mask AP50-95 [95% CI] | Circle / helipad / semicircle AP50 |
|---|---|---|---|
| ONNX CPU | 0.2416 [0.1970, 0.3598] | 0.1446 [0.1169, 0.2075] | 0.5733 / 0.1515 / 0.0000 |
| Hailo-10H HEF | 0.2817 [0.2181, 0.4158] | 0.1789 [0.1342, 0.2701] | 0.5738 / 0.1386 / 0.1327 |

These wide, overlapping intervals and three semicircle instances do not establish an
accuracy improvement from quantization. The legacy model's weak real helipad detection
remains. No test split was used to calibrate the compiler or tune this comparison.
