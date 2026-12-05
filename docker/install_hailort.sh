#!/usr/bin/env bash
# Optional SDK input may be absent. Supplied but broken SDK input must fail the build.
set -euo pipefail

wheel_dir=${1:-/tmp/wheels}
shopt -s nullglob
wheels=("$wheel_dir"/*.whl)
if ((${#wheels[@]} == 0)); then
  echo 'Hailo integration unavailable: no optional SDK wheels supplied; CPU-only image.'
  exit 0
fi

python3 -m pip install --break-system-packages "${wheels[@]}"
# Import resolves the native extension/library too. No device is opened at build time.
python3 - <<'PY'
import hailo_platform
from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice

print(f"HailoRT native API import verified: {hailo_platform.__version__}")
PY
