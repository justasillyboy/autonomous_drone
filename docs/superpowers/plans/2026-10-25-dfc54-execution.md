# DFC 5.4 execution plan

> **For agentic workers:** Execute inline with superpowers:executing-plans. The owner authorized continued compilation work; use the existing in-place branch. Do not bypass failed mandatory host requirements.

**Goal:** Compile the actual UAV raw-head model for Hailo-10H and validate the artifact on
an appropriate matching runtime.

**Architecture:** Inspect the supplied licensed wheel, prepare calibration in the project
environment and execute a standalone job in an isolated SDK environment on supported
Linux x86-64. Keep the verified Pi 5.1.1 stack until compatibility is established.

**Tech stack:** DFC 5.4.0, Ubuntu 22.04/24.04 x86-64 with AVX and >=16 GB RAM (32 GB recommended),
separate Python 3.10 SDK environment for this wheel's pinned dependency set.

**Spec:** ADR-0011 and M4 in the approved project design; supplied wheel METADATA and
`check_system_requirements.sh` are the concrete execution constraints.

## Constraints and review focus

- Preserve credentials, the original downloaded wheel, frozen splits and legacy/goldens.
- SDK pydantic 2.0.2 and project pydantic>=2.7 must not share a resolver environment.
- A standalone job, fake SDK boundary check or tiny ISA probe is not compilation evidence.
- Use bounded attempts with preserved stage logs and standard allocation settings.
- Do not treat a 5.4 HEF as compatible with Pi runtime 5.1.1 without verification.

### Task 1: Wheel and available-host preflight

- [x] Find supplied wheel, inspect hashes/version/dependency and bundled requirements.
- [x] Run a bounded x86-64 AVX probe and inspect Docker memory.
- [x] Inspect the owner's existing Ubuntu VM without changing its suspended state.
- [x] Record unsupported local requirements and avoid full dependency/compile installation.

### Task 2: Isolated job handoff

- [x] Reuse exact project preprocessing to prepare 178 frozen TRAIN images at 416 RGB uint8.
- [x] Include model/calibration hashes, source membership, graph cuts and normalization.
- [x] Prepare standalone Python 3.10 SDK script, one-hour attempt cap and preserved logs.
- [x] Check syntax, input hashes, insufficient-memory rejection and ZIP integrity.

### Task 3: Actual execution and device verification

- [ ] Obtain a supported Linux x86-64 host with adequate RAM and AVX.
- [ ] Install the licensed SDK in isolation; verify dependency resolution/import.
- [ ] Parse, optimize, compile; retain HARs, log, versions, exit code and HEF hash.
- [ ] Establish matching runtime compatibility, then execute the custom HEF on the Pi.
- [ ] Evaluate accuracy and ten-minute stage/thermal performance before marking M4 complete.
