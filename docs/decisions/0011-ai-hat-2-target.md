# ADR-0011: Target the supplied Raspberry Pi AI HAT+ 2 (Hailo-10H)

- **Status:** Superseded by [ADR-0012](0012-pi5-8gb-hailo-8l-target.md) (the board was borrowed)
- **Date:** 2026-10-25
- **Authority:** The owner identified the connected board as AI HAT+ 2; live Pi PCIe
  enumeration reports Hailo-10H, vendor/device `1e60:45c4`.
- **Code:** `edge/src/uav_edge/hailo_compile.py`, `edge/src/uav_edge/runtime/hailo.py`

## Context

The original approved design assumed Hailo-8L. The supplied board is the newer AI HAT+ 2.
The connected host is Raspberry Pi 5 Model B with 64-bit Raspberry Pi OS Trixie and a
matching installed kernel/header pair. No Hailo driver or runtime was present initially.
The accelerator families use different software packages and compiled model artifacts.

## Decision

Use the Raspberry Pi repository's `hailo-h10-all` stack for this device. Keep driver,
HailoRT and Python bindings aligned. Verify the firmware-reported architecture after
installation and reboot. Set the compiler target to `hailo10h` by default; retain explicit
`hailo8l`/`hailo8` selection for reproducing earlier work with the corresponding toolchain.
A generic model inference smoke verifies hardware setup; only a custom UAV segmentation
HEF can establish the project's edge metrics and HIL results.

Use the official Raspberry Pi installation path and Hailo's Model Zoo/toolchain release
matched to the installed runtime. Do not substitute a newer precompiled HEF merely because
its hardware architecture matches: runtime/HEF release compatibility also matters.

## Consequences

- Earlier Hailo-8L assumptions in the design and historical measurements remain historical;
  they do not describe the supplied hardware. No throughput estimate transfers to Hailo-10H.
- The compiler wrapper can select the correct target without implying that compilation has
  actually run. The licensed x86-64 DFC and a custom compiled model remain prerequisites.
- The ROS container's Python ABI, runtime library and driver must match. Debian Trixie's
  system Python bindings cannot simply be copied into a Jazzy/Ubuntu Python3.12 container.
- Preserve mission goldens, frame conventions, frozen splits and all legacy source.

## Sources

- [Raspberry Pi AI software setup](https://www.raspberrypi.com/documentation/computers/ai.html)
- [Raspberry Pi AI HAT models](https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html)
- [Hailo Apps version combinations](https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/config/config.yaml)
