#!/usr/bin/env bash
# N headless simulated matches with consecutive seeds, then the referee report.
#   scripts/run_monte_carlo.sh 50 qualifier [first_seed]
# Needs the simulation image (docker compose -f docker/compose.yaml build sim) and the model in
# assets/. The referee ends each run; MATCH_TIMEOUT_S caps wall time on slow renderers.
set -euo pipefail
N=${1:-50}
ROUND=${2:-qualifier}
FIRST=${3:-0}
WEIGHTS=${WEIGHTS:-yolo11s-seg_synth_export-2026-04-24.onnx}
IMAGE=${IMAGE:-uav-sim:latest}
MATCH_TIMEOUT_S=${MATCH_TIMEOUT_S:-3600}
if ! [[ "$N" =~ ^[1-9][0-9]*$ && "$FIRST" =~ ^[0-9]+$ ]]; then
  echo "N must be a positive integer; first_seed must be a nonnegative integer" >&2; exit 2
fi
case "$ROUND" in qualifier|finals) ;; *) echo "round must be qualifier or finals" >&2; exit 2 ;; esac
N=$((10#$N)); FIRST=$((10#$FIRST))
mkdir -p results
OUT=$(mktemp -d "$PWD/results/mc-$ROUND-XXXXXX")
echo "Monte Carlo artifacts: $OUT"
python3 - "$OUT/attempts.json" "$ROUND" "$FIRST" "$N" <<'PY'
import json, sys
from pathlib import Path
path, round_, first, n = sys.argv[1:]
Path(path).write_text(json.dumps([
    {"scenario": f"{round_}-{seed:05d}", "returncode": None}
    for seed in range(int(first), int(first) + int(n))
], indent=2) + "\n")
PY
for ((seed = FIRST; seed < FIRST + N; seed++)); do
  echo "=== $ROUND seed $seed"
  RC=0
  docker run --rm --network none -v "$PWD/assets:/assets:ro" -v "$OUT:/results" "$IMAGE" \
    timeout --signal=INT --kill-after=30 "$MATCH_TIMEOUT_S" ros2 launch uav_bringup sim.launch.py \
    weights:="/assets/$WEIGHTS" seed:="$seed" round:="$ROUND" random_layout:=true \
    results_dir:=/results exit_after_result:=true > "$OUT/seed$seed.log" 2>&1 || RC=$?
  python3 - "$OUT/attempts.json" "$((seed - FIRST))" "$RC" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
attempts = json.loads(path.read_text())
attempts[int(sys.argv[2])]["returncode"] = int(sys.argv[3])
temp = path.with_suffix('.tmp')
temp.write_text(json.dumps(attempts, indent=2) + "\n")
temp.replace(path)
PY
done
docker run --rm --network none -v "$OUT:/results" "$IMAGE" \
  python3 -m uav_sim.report /results --out /results/report.md --require-complete
