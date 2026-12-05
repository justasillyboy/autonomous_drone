"""Result-driven exit uses actual ROS contexts (colcon only)."""

import json
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip("rclpy")

from uav_core.types import FlightCommand, Phase  # noqa: E402
from uav_sim.direction_check_node import DirectionCheckNode  # noqa: E402
from uav_sim.referee_node import RefereeNode  # noqa: E402


@pytest.mark.parametrize("kind", ["direction", "referee"])
def test_completed_result_can_end_the_ros_process_without_waiting_for_a_wall_timeout(
    tmp_path, kind
):
    rclpy.init(
        args=["--ros-args", "-p", f"results_dir:={tmp_path}", "-p", "exit_after_result:=true"]
    )
    node = DirectionCheckNode() if kind == "direction" else RefereeNode()
    try:
        if kind == "direction":
            node.pose = (0, 0, 3, 0)
            node.check = SimpleNamespace(
                done=True,
                passed=True,
                results={"descend": {"ok": True}},
                update=lambda *_: FlightCommand(Phase.SEARCHING, "DONE"),
            )
            path = tmp_path / "direction_check.json"
        else:
            node.ref.start(0.0)
            node.ref.drone(1.0, 22.25, 6.0, 3.3)
            node.ref.drone(2.0, 22.25, 6.0, 0.1)
            path = tmp_path / "qualifier-00000.json"
        node.on_timer()
        result = json.loads(path.read_text())
        assert result.get("passed", result.get("finished")) is True
        assert not rclpy.ok(context=node.context)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
