# ADR-0012: Target the team's own Raspberry Pi 5 8 GB + Hailo-8L (13 TOPS)

- **Status:** Accepted
- **Date:** 2026-12-17
- **Authority:** The owner stated that the whole project (this competition stack and the NCKH
  2027 pollution UAV) moves to a Raspberry Pi 5 8 GB with a Hailo-8L 13 TOPS accelerator, and that
  the AI HAT+ 2 / Hailo-10H used so far was borrowed.
- **Supersedes:** [ADR-0011](0011-ai-hat-2-target.md)
- **Code:** `edge/src/uav_edge/hailo_compile.py`, `edge/src/uav_edge/runtime/hailo.py`

## Context

ADR-0011 targeted the AI HAT+ 2 (Hailo-10H) because that was the board on hand. It was lent to
the team and is no longer the target. The owned accelerator is a Hailo-8L (13 TOPS; the 26 TOPS
part is the Hailo-8). Hailo-8/8L and Hailo-10H use different compiler and runtime generations,
and a HEF compiled for one architecture does not run on the other.

The new board has not been inspected yet (it was unreachable on 17 December 2026); its memory
size and the accelerator's identity come from the owner and must be confirmed on the device
(`free -h`, `lspci`, `hailortcli fw-control identify`) before any measurement is recorded.

## Decision

- Default the compiler target to `hailo8l`. Keep `hailo8` and `hailo10h` selectable for
  reproducing earlier work.
- Use the Raspberry Pi OS Hailo-8/8L stack (`hailo-all`: driver, HailoRT, Python bindings) on
  the Pi and a Dataflow Compiler release that supports `hailo8l` and matches that HailoRT, per
  Hailo's version table. The Hailo-10H toolchain (DFC 5.x, `hailo-h10-all`) is not used for the
  new target.
- The backend keeps the HailoRT InferModel API; confirm it on the installed HailoRT version.

## Consequences

- Every Hailo-10H artefact and number (DFC 5.4 HEF, 28.05 FPS over 600 s, stage latencies,
  HIL and Monte Carlo runs that used it) stays as recorded evidence of the borrowed hardware.
  None of it transfers to the Hailo-8L; the README and docs label it that way.
- To be redone on the new target: install and verify the Hailo-8L stack, compile the custom UAV
  model for `hailo8l` on an x86-64 host (Kaggle, as before), re-check accuracy after
  quantisation, rerun the edge benchmarks and the HIL runs that depend on the accelerator.
- The 8 GB Pi gives more headroom than before; no memory figure is assumed until measured.
- Mission goldens, frame conventions, frozen splits and all legacy source are unaffected.
