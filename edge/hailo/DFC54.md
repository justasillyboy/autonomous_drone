# Supplied DFC 5.4 wheel: preflight and isolated compilation job

On 25 October 2026 the owner downloaded Hailo Dataflow Compiler 5.4.0 for Linux x86-64.
Its SHA256 and observations are in [dfc54-preflight.json](dfc54-preflight.json).
The verified Pi host still runs driver/runtime/firmware 5.1.1. The exact recovered HEF has now executed on that unchanged stack; see the
local recovery and device measurements below.

## Local execution findings

- Docker runs amd64 binaries through emulation. A minimal AVX instruction executed with
  exit 0; this is narrower than importing TensorFlow or running the SDK.
- Docker exposes 8321994752 bytes of RAM (about 7.75 GiB). The SDK's bundled checker requires
  16 GB, recommending 32 GB. Full dependency installation and compilation were not started.
- The existing Parallels VM is Ubuntu 24.04.3 **ARM64**, with 2 CPUs and 4096 MB RAM. It was
  inspected while suspended, without starting it or changing any settings. It cannot run
  this x86-64 wheel natively and has less memory than the mandatory minimum.
- The supplied SDK metadata pins `pydantic==2.0.2`, while `uav-core` requires
  `pydantic>=2.7`. Installing both in one environment is not a valid dependency solution.
  `matplotlib==3.5.2` also motivates a separate Python 3.10 SDK environment with prebuilt
  wheels, rather than assuming Python 3.12 support for every transitive dependency.

At the end of local preparation on 25 October, native SDK import, parse, optimization and
allocation were unverified. The hosted execution below supersedes those pending stages.

## Prepared handoff

`output/hailo10h-dfc54-remote-job.zip` contains a standalone SDK script, the legacy
three-class ONNX, a precomputed uint8 calibration tensor and hashes. Calibration shape is
`(178,416,416,3)`; all 178 images belong to the frozen real training partition. The tensor
was produced with the project's existing letterbox/RGB implementation. The job records
all 10 graph cut nodes and the original input hashes. It imports no UAV package and keeps
SDK dependencies separate from the application environment.

The archive has been checked for model/calibration hashes, Python 3.10 syntax and ZIP
integrity. Its preflight was executed in a small x86-64 Python 3.10 container and rejected
insufficient effective cgroup RAM before importing the SDK. Five controlled-host
regressions cover missing AVX, cgroup v1/v2 and ancestor limits, and a sufficient-host
fixture. That preparation did not produce a HEF.

The included README describes Ubuntu 22.04/24.04 x86-64 with AVX and at least 16 GB RAM
(32 GB recommended), an isolated Python 3.10 SDK environment, and these final steps:

```bash
python -m pip check
sha256sum -c SHA256SUMS
python compile_job.py --check
set -o pipefail
timeout --signal=INT --kill-after=30 3600 python -u compile_job.py 2>&1 | tee compile.log
```

The single attempt uses standard allocator settings, emits stage names and saves parsed
and quantized HARs before compilation. It preserves an existing HEF. Keep logs and any
failure; no automatic retry is hidden. After a successful compile, verify the SDK/runtime
pairing and execute the actual model on the Pi before reporting NPU accuracy/latency or HIL.

The downloaded wheel's browser suffix `(5).whl` must be removed in a separate canonical
copy for pip installation; the original download is retained unchanged. A verified
canonical copy is ready at `output/hailo_dataflow_compiler-5.4.0-py3-none-linux_x86_64.whl`. The compiler is
licensed vendor software and is not committed or included in the handoff ZIP.

Sources: the supplied wheel's METADATA and bundled `check_system_requirements.sh`,
[Raspberry Pi setup](https://www.raspberrypi.com/documentation/computers/ai.html),
[Hailo Model Zoo requirements](https://github.com/hailo-ai/hailo_model_zoo/blob/v5.4.0/docs/GETTING_STARTED.rst),
[Hailo release mapping](https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/config/config.yaml).

## Hosted option

[Kaggle Notebook specifications](https://www.kaggle.com/docs/notebooks) list x86 CPU
platforms and 30 GB RAM for CPU sessions (29 GB for P100/T4 GPU sessions). This can satisfy
the SDK memory floor; actual distribution, AVX, package installation and runtime access
still need preflight verification. No cloud account was accessed and no remote workload
was started during local preparation on 25 October.

## Kaggle execution on 26 October 2026

The owner signed in and authorized uploading the supplied compiler and reviewed job.
The input dataset and notebook were verified **Private**. No API credentials were created
or extracted. [Execution record](kaggle-dfc54-execution.json) contains host and input hashes.

The actual CPU session runs Ubuntu 24.04.5 x86-64 with AVX and four CPUs. Host memory is
33,658,159,104 bytes; the effective cgroup cap is 32,212,254,720 bytes. Kaggle's kernel uses
Python 3.13.15. Existing uv 0.13.5 created a separate managed Python 3.10.22 environment
under `/kaggle/temp/uav-dfc54-sdk`, including development headers. The reviewed job's
`--check` passed after verifying all input hashes, before SDK installation.

Ubuntu `libgraphviz-dev` was added because the executable existed without its headers.
CPU PyTorch 2.9.1 and torchvision 0.24.1 were installed from the official PyTorch index.
The supplied DFC 5.4.0 wheel installed successfully, `pip check` found no broken
requirements, and a real `ClientRunner(hw_arch="hailo10h")` was constructed. SDK logs
explicitly report CPU fallback.

One compilation process runs under `timeout --signal=INT --kill-after=30 3600` with
standard allocator settings. Exclusive attempt and log files prevent accidental reruns.
Parse succeeded and saved `parsed.har` (41,082,880 bytes); optimization saved
`quantized.har` (202,577,920 bytes). The allocator could not fit a single context
(`lcus=157/80`) and continued through the SDK's multi-context flow. A final HEF is still
not recovered. After interactive-session inactivity, Kaggle started a new kernel and
the old work directory and SDK environment were absent (verified at 01:43 UTC on
26 October). The earlier logs reached valid partitions with four contexts, but no final
exit status or HEF was downloaded. HAR existence observed in that session does not
establish successful compilation or device execution; those ephemeral files were lost.

The SDK automatically reduced optimization to level 0 because the CPU session has no
GPU and the input set is smaller than its recommended 1024 images. It selected 64 entries
from the prepared 178 training images. Its warning says production accuracy may be
suboptimal. It also reports channel minima `(33,9,14)` instead of zero for normalization;
the supplied uint8 tensor's hash matches the shared RGB/letterbox preparation. Preserve
these warnings and measure quantized accuracy before using the artifact in a flight loop.

The staged notebook is available locally as
`output/uav-hailo10h-dfc54-kaggle.ipynb`; all ten code cells passed syntax validation.
It contains commands and hashes, with no compiler wheel or training tensor embedded.
Run stages manually, inspect each return code and retain the result ZIP. The actual
private notebook also retains the initial missing-header and not-yet-finished Torch
guards; neither guard started the blocked installation.

### Saved batch recovery

The interactive record was saved as private Quick Version 1. The revised notebook was
imported and launched once using **Save Version → Save & Run All**, named
`Batch attempt 2 - bounded DFC54` (version 2, script version ID `362315428`). Its viewer
shows Private, CPU accelerator None and live batch logs. Installation, preflight,
`pip check`, and the Hailo-10H ClientRunner probe passed again; the bounded compile stage
started at job elapsed 240.2 seconds. It returned **exit 0** at elapsed 2048.1 seconds.
The SDK's parse/optimize/compile pipeline took 1789.686 seconds; the complete Kaggle job
finished successfully in 2074.0 seconds. The archive was saved before completion.

Remote result: `uav-yolo11s-hailo10h-dfc5.4.hef`, SHA256
`c8527cc634df6d6151203d5fd02a6355e0a8f9a06eaa7b75a63c4ccc52fb8bee`.
The `uav-dfc54-results.zip` SHA256 printed by the job is
`39b49bee0f9d66313202ccbdf96a1a86d61893c0960eebb8bd0e7029f4b00f80`.
These hashes are remote evidence until the downloaded bytes are checked locally. The
browser download opened a tab that its URL policy rejected as invalid, so the owner was
asked to download the visible ZIP manually. No bypass or API credential extraction was
attempted. Pi runtime compatibility, accuracy and latency remain unverified.

[Standalone batch runner](kaggle_dfc54_batch.py) is embedded byte-for-byte in
`output/uav-hailo10h-dfc54-batch.ipynb`. It waits synchronously for each stage so the saved
version owns the workload. Timeouts and interruption stop the entire process group,
including descendants that outlive their leader, before final evidence is archived.
Five real-subprocess regressions cover failed commands, timeout, cancellation, surviving
descendants and result-archive exclusions. The full Python suite passes 411 tests with
four skips; this does not exercise the compiler allocator or the Pi's custom HEF path.

Download `uav-dfc54-results.zip` from the saved version after completion and inspect
`run-result.json`. A successful Kaggle job status alone is not proof of a compiled model:
the notebook intentionally saves explicit failure metadata and logs if a stage fails.
The archive includes logs, settings and HAR/HEF artifacts, excluding the licensed wheel,
ONNX, calibration tensor, SDK environment and symlinks. There is no automatic retry.


### Local recovery and actual Pi execution

The owner downloaded the archive into Downloads. It was copied to
`output/hailo-dfc54-results-20261026/`, CRC-checked, extracted and verified against both
remote SHA256 values above. The 14,016,512-byte HEF was transferred to the Pi and parsed
as a four-context HAILO10H-compatible model. Actual project HailoBackend execution produced
ten finite float32 output tensors. No driver, runtime or firmware upgrade was necessary.

[Custom smoke](../benchmarks/pi5-hailo10h-custom-smoke.json),
[sustained stage benchmark](../benchmarks/pi5-hailo10h-600s.json),
[frozen validation](../../ml/experiments/baseline/pi5-hailo10h-val-20261026.json) and
[recorded replay](../../docs/experiments/video/2026-10-26-output8-npu.json) supersede the
previous pending device checks. The measured stage pipeline sustains 28.05 FPS for 600 s;
this excludes capture, undistortion, ROS and physical control. ROS-container Python ABI
and HIL remain separate unverified work.
