# AI HAT+ 2 setup and verification (historical)

> **Superseded by [ADR-0012](../../docs/decisions/0012-pi5-8gb-hailo-8l-target.md).** The AI HAT+ 2 was
> borrowed; the target is now the team's own Pi 5 8 GB + Hailo-8L. Install the Raspberry Pi OS
> Hailo-8/8L stack (`sudo apt install hailo-all`, reboot, then `hailortcli fw-control identify`)
> and compile for `hailo8l` with a matching Dataflow Compiler. This page records what was done on
> the borrowed board.


The supplied hardware is Raspberry Pi 5 Model B Rev 1.1 with **AI HAT+ 2 / Hailo-10H**.
This supersedes the old Hailo-8L assumption (ADR-0011). The following was executed over SSH
on 25 October 2026; passwords are not stored in this repository.

## Installed host stack

| Component | Verified state |
|---|---|
| OS | Raspberry Pi OS, Debian 13 Trixie, ARM64 |
| Running kernel | `6.18.50+rpt-rpi-2712` |
| Kernel headers | Installed for the running kernel |
| PCI identity | Hailo-10H, `1e60:45c4` |
| Driver | `hailo1x_pci` 5.1.1, installed through DKMS |
| HailoRT / firmware | 5.1.1 / 5.1.1 |
| Python binding | `python3-h10-hailort` 5.1.1-1, Python 3.13.5 |
| Device | `/dev/hailo0`, available after reboot |
| PCIe link | 8.0 GT/s, one lane |
| Camera discovery | `rpicam-hello --list-cameras`: no cameras available |

The Hailo host installation follows the
[official Raspberry Pi instructions](https://www.raspberrypi.com/documentation/computers/ai.html):

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends dkms hailo-h10-all
sudo reboot
```

The host already had a matching kernel/header pair. The installation added the Hailo
packages and their required dependencies.
AI HAT+ 2 applies its PCIe configuration automatically; no boot configuration override was
added. The original `.local` resolution issue disappeared after the network connection
and reboot; both IP-based SSH and `raspberrypi.local` were verified.

After reboot:

```bash
/usr/sbin/dkms status
/usr/sbin/modinfo hailo1x_pci
ls -l /dev/hailo0
hailortcli scan
hailortcli fw-control identify
python3 -c 'import hailo_platform; print(hailo_platform.__version__)'
vcgencmd measure_temp
vcgencmd get_throttled
rpicam-hello --list-cameras
```

Do not publish a board serial number from the raw identify output. The evidence JSON
contains architecture and versions only.

## Generic inference smoke

The packaged `/usr/share/hailo-models/yolov5n_seg_h10.hef` was run through the Python
InferModel API with batch 1, round-robin scheduling, uint8 zero input and float32 outputs.
Three warmup frames preceded 32 measured synchronous calls. Every output was finite.

| Observation | Measured value |
|---|---|
| Input | 640x640x3 |
| `configured.run` p50 / p95 / p99 | 87.865 / 92.841 / 93.615 ms |
| SoC temperature after | 69.2°C |
| Throttle flags after | `0x0` |

[Versioned measurement](../benchmarks/pi5-hailo10h-setup-smoke.json) includes the HEF hash
and output shapes. This verifies setup and the low-level API used by the project. It is a
short generic model smoke, not custom UAV accuracy, end-to-end latency, a ten-minute
thermal benchmark or an HIL result. The generic YOLOv5 COCO head layout/class mapping is
different from the project's three-class raw heads.

The installed 5.1.1 CLI has two observed limitations: `hailortcli run` rejects H10 and
requests `run2`; `run2` also exits with `HAILO_NOT_IMPLEMENTED(7)` while getting the default
streams interface for this packaged segmentation HEF. Python InferModel succeeds. Do not
interpret either CLI failure as a missing accelerator, or hide it in the evidence.

A minimal repeatable InferModel check is:

```python
import numpy as np
from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice

params = VDevice.create_params()
params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
with VDevice(params) as device:
    model = device.create_infer_model("/usr/share/hailo-models/yolov5n_seg_h10.hef")
    model.set_batch_size(1)
    model.input().set_format_type(FormatType.UINT8)
    for output in model.outputs:
        output.set_format_type(FormatType.FLOAT32)
    with model.configure() as configured:
        bindings = configured.create_bindings()
        image = np.zeros(model.input().shape, np.uint8)
        bindings.input().set_buffer(image)
        outputs = {
            name: np.empty(model.output(name).shape, np.float32) for name in model.output_names
        }
        for name, buffer in outputs.items():
            bindings.output(name).set_buffer(buffer)
        configured.run([bindings], 1000)
        assert all(np.isfinite(buffer).all() for buffer in outputs.values())
```

## Runtime and integration boundaries

The host Python 3.13 binding is usable from an isolated venv created with
`python3 -m venv --system-site-packages <venv>`. Project core/edge wheels and CPU ONNX
Runtime were installed there without modifying the system Python packages. The setup
and benchmark files are under `~/uav-validation/2026-10-25/` on the Pi.

The ROS Jazzy container uses Python 3.12 on Ubuntu Noble. It needs its own matching ARM64
binding and compatible native HailoRT library. Copying the host Python 3.13 binding or
Debian Trixie runtime library into that container does not establish ABI compatibility.
The existing container Hailo integration remains unverified.

At the end of the initial 25 October setup, a custom UAV HEF had not been compiled. The
subsequent 26 October saved Kaggle batch produced that HEF successfully; see
[compilation evidence](DFC54.md). Local download, runtime compatibility, custom UAV NPU
inference, sustained NPU thermals, camera capture and HIL remain separate acceptance work.
The CPU ten-minute reference is now measured in [benchmark records](../benchmarks/README.md).

## Prepared custom-model inputs

`output/hailo10h-compile-inputs-20261025.zip` was prepared locally and integrity-checked.
It contains the legacy three-class UAV ONNX at 416, all 178 frozen real training images,
project core/edge wheels, graph cut nodes, source hashes and Linux compilation commands.
No validation/test frames or licensed compiler are included. SHA256SUMS covers 183 input
files; the ZIP has 184 files including that checksum list. This historical 5.1 handoff was
not executed; the separate 5.4 job is described below.

The official [compiler download page](https://hailo.ai/developer-zone/software-downloads/)
redirects to sign-in. Obtain a Hailo-10-capable release compatible with runtime 5.1.1;
[Model Zoo 5.1.0 guidance](https://github.com/hailo-ai/hailo_model_zoo/blob/v5.1.0/docs/GETTING_STARTED.rst)
specifies DFC 5.1.0 on Linux with Python 3.10–3.12. Use Python 3.12 for this
project wrapper, whose packages require Python >=3.12. The compiler is not installed
on the Pi.

## Subsequent compiler download

The owner supplied DFC 5.4.0. [Preflight findings](DFC54.md) record its hash, the local
Docker memory limit, the existing ARM64 Ubuntu VM and the SDK/application dependency
conflict. `output/hailo10h-dfc54-remote-job.zip` is the current isolated handoff. The earlier
5.1 input ZIP remains a prepared historical artifact. A private saved Kaggle batch using
5.4 completed successfully and retained HEF/HAR/log artifacts. Its remote HEF hash is
recorded in DFC54.md; local verification and execution on the Pi's 5.1.1 runtime remain open.
