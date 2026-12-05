#!/usr/bin/env bash
# Run the HIL stack in an already-extracted ARM64 ROS rootfs, without host installs.
# UAV_RUNTIME_DIR contains rootfs/, results/ and cyclonedds.xml (host-side paths).
set -euo pipefail
uav_runtime=${UAV_RUNTIME_DIR:?Set UAV_RUNTIME_DIR to the isolated runtime directory}
uav_peer=${PEER_IP:?Set PEER_IP to the simulation host address}
uav_iface=${IFACE:-wlan0}
uav_domain=${ROS_DOMAIN_ID:-88}
if [[ "$uav_runtime" != /* || ! -d "$uav_runtime/rootfs" || ! -f "$uav_runtime/cyclonedds.xml" ]]; then
  echo "UAV_RUNTIME_DIR must be absolute and contain rootfs/ and cyclonedds.xml" >&2
  exit 2
fi
mkdir -p "$uav_runtime/results"
exec bwrap --die-with-parent --unshare-user --uid 0 --gid 0 \
  --unshare-pid --unshare-ipc --unshare-uts --hostname uav-hil \
  --bind "$uav_runtime/rootfs" / --proc /proc --dev /dev \
  --tmpfs /tmp --tmpfs /run --tmpfs /dev/shm \
  --ro-bind "$uav_runtime/cyclonedds.xml" /etc/uav-cyclonedds.xml \
  --bind "$uav_runtime/results" /results --clearenv \
  --setenv HOME /root \
  --setenv PATH /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --setenv IFACE "$uav_iface" --setenv PEER_IP "$uav_peer" \
  --setenv ROS_DOMAIN_ID "$uav_domain" --setenv ROS_LOG_DIR /results/ros-log \
  --setenv RMW_IMPLEMENTATION rmw_cyclonedds_cpp \
  --setenv CYCLONEDDS_URI file:///etc/uav-cyclonedds.xml \
  --setenv PYTHONUNBUFFERED 1 --chdir /repo /entrypoint.sh "$@"
