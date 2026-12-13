# Kaggle DFC execution plan

> **For agentic workers:** Execute inline with superpowers:executing-plans. The owner confirmed the Kaggle account and logged in explicitly for this work. Keep inputs and notebook private.

**Goal:** Run the prepared DFC 5.4 job on Kaggle and retain the actual outcome and artifacts.

**Architecture:** A private input dataset holds the supplied licensed SDK and reviewed
prepared job. A notebook validates input hashes and host resources, installs an isolated
Python 3.10 SDK environment, executes one bounded compilation attempt, and packages results.
The Pi 5.1.1 runtime stays unchanged until HEF compatibility is established.

**Spec:** ADR-0011 and `2026-10-25-dfc54-execution.md`; the owner's Kaggle instruction.

## Constraints and review focus

- Never publish the vendor wheel, training inputs or output notebook.
- Preserve all logs and failed stages; do not claim that preparing a notebook is compilation.
- Validate effective RAM/AVX/Ubuntu and input hashes before large dependency installation.
- Use a separate SDK environment; do not install the conflicting SDK in the application environment.
- Use standard allocation settings and a one-hour attempt limit; no hidden retries.

### Task 1: Prepare and validate notebook

- [x] Build notebook cells for verified inputs, host preflight, isolated setup and bounded execution.
- [x] Validate notebook JSON and all 10 code cells with AST; actual input and host preflight passed remotely.

### Task 2: Private Kaggle execution

- [x] Verify the owner is signed in; no API credentials are present locally.
- [x] Upload reviewed compiler/job to a private dataset and enter staged notebook cells (ledgered substitution for import).
- [x] Check actual host resources, install dependencies and verify SDK import.
- [x] Run bounded compile attempt and save logs/HAR/HEF in private Kaggle version 2 (first interactive workspace expired before recovery).

### Task 3: Record and continue

- [ ] Download result artifacts and document actual outcome and remaining compatibility work.
- [ ] Verify a compatible runtime before executing the custom model on the Pi.

### Recovery: durable batch execution

The interactive workspace expired before artifacts were downloaded. The filesystem
recovery check confirmed that neither the old SDK nor work directory remains. Preserve
the earlier observed stages without claiming an HEF or final exit code.

- [x] Add a synchronous standalone batch runner and notebook. Keep exact input hashes,
  isolated Python, standard allocator and one-hour compile bound. Always archive logs
  and explicit failure metadata; never include wheel/model/calibration in the result ZIP.
- [x] Verify failure/timeout retention and archive exclusions with real subprocess tests.
- [x] Save the old interactive draft as a private snapshot, import the batch notebook and
  start one clearly labeled second attempt using Save & Run All.
- [ ] Verify saved-version status and download actual outputs before claiming success.
