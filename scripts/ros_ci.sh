#!/usr/bin/env bash
# Build and test ros2_ws inside a ros:jazzy-ros-base container (CI and local use the same).
#   docker run --rm -v "$PWD":/repo -w /repo ros:jazzy-ros-base scripts/ros_ci.sh
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
# Keep launch-test topics/commands away from any concurrently running SITL container.
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-91}
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
    python3-pip python3-pytest ros-jazzy-mavros-msgs ros-jazzy-launch-testing-ros \
    ros-jazzy-gz-sim-vendor ros-jazzy-gz-plugin-vendor >/dev/null

# Include uav_ml's label reader for the native dataset round-trip tests; no training
# framework is installed. Keep Debian's numpy 1.26 for ROS's compiled extensions.
pip3 install -q --break-system-packages -c ros2_ws/constraints.txt ./uav_core ./edge ./ml

# Build outside the source tree so the mounted repo stays clean.
WS=/tmp/ros_ws
mkdir -p "$WS"
cp -r ros2_ws/src "$WS/"
cd "$WS"
set +u
source /opt/ros/jazzy/setup.bash
set -u
colcon build --event-handlers console_direct-
TEST_STATUS=0
colcon test --event-handlers console_direct- --return-code-on-test-failure || TEST_STATUS=$?
# Always print the failing assertions before an ephemeral CI container is removed.
colcon test-result --verbose || TEST_STATUS=$?
exit "$TEST_STATUS"
