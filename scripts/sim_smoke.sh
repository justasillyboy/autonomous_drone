#!/usr/bin/env bash
# Simulation smoke test, run by .github/workflows/sim-smoke.yml after the image is built.
#   scripts/sim_smoke.sh <image> <weights file name under assets/>
# Every phase runs even if an earlier one fails; each prints the tail of its log as a GitHub
# annotation (readable without downloading logs) and the script fails if any phase failed.
set -uo pipefail
if [ "$#" -ne 2 ]; then
  echo "usage: $0 <image> <weights filename under assets/>" >&2; exit 2
fi
IMAGE=$1
WEIGHTS=/assets/$2
mkdir -p results
RUN_DIR=$(mktemp -d "$PWD/results/smoke-XXXXXX")
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPORT="$REPO/ros2_ws/src/uav_sim/uav_sim/report.py"
echo "Simulation artifacts: $RUN_DIR"
STATUS=0
DIRECTION_TIMEOUT_S=${DIRECTION_TIMEOUT_S:-600}
MATCH_TIMEOUT_S=${MATCH_TIMEOUT_S:-3600}

# Lines that explain a match: FC messages (PreArm, EKF, GPS, mode changes), arming, the
# mission phases, refusals and errors. The shutdown noise after the timeout is left out.
DIAG='FCU|PreArm|[Aa]rm|EKF|GPS|GUIDED|LAND|[Tt]akeoff|phase|refused|rejected|unavailable|ERROR|Error|direction check|referee|score'

annotate() {  # level, title, file: diagnostic lines, then the last 30 lines
  local body
  body=$( (grep -E "$DIAG" "$3" | grep -v -E 'Traceback|^\s+File ' | head -n 80
    echo "--- tail"; tail -n 30 "$3") | python3 -c \
    'import sys; print(sys.stdin.read().replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A"))')
  echo "::$1 title=$2::$body"
}

phase() {  # name, timeout seconds, command...
  local name=$1 secs=$2
  shift 2
  echo "=== $name"
  docker run --rm --network none -v "$PWD/assets:/assets:ro" -v "$RUN_DIR:/results" "$IMAGE" \
    timeout --signal=INT --kill-after=30 "$secs" "$@" > "$RUN_DIR/$name.log" 2>&1
  local rc=$?
  annotate notice "$name (exit $rc)" "$RUN_DIR/$name.log"
  return $rc
}

phase world 120 bash -c 'set -x; ros2 run uav_sim make_world --seed 0 --out /results/world \
  && export SDF_PATH=/results/world/models:$ARDUPILOT_GAZEBO/models \
  && export GZ_SIM_RESOURCE_PATH=$SDF_PATH \
  && which gz && gz sdf -k /results/world/competition_field.sdf \
  && gz sdf -k /results/world/models/iris_downcam/model.sdf' || STATUS=1

phase direction_check "$DIRECTION_TIMEOUT_S" ros2 launch uav_bringup sim.launch.py weights:="$WEIGHTS" \
  mode:=direction_check results_dir:=/results exit_after_result:=true
RC=$?
# Legacy launch timeout 124 is accepted only with a fresh valid result below.
if [ "$RC" -ne 0 ] && [ "$RC" -ne 124 ]; then STATUS=1; fi
python3 "$REPORT" "$RUN_DIR/direction_check.json" --check direction || STATUS=1

phase qualifier "$MATCH_TIMEOUT_S" ros2 launch uav_bringup sim.launch.py weights:="$WEIGHTS" seed:=0 \
  results_dir:=/results exit_after_result:=true
RC=$?
if [ "$RC" -ne 0 ] && [ "$RC" -ne 124 ]; then STATUS=1; fi
python3 "$REPORT" "$RUN_DIR/qualifier-00000.json" --check mission || STATUS=1
exit $STATUS
