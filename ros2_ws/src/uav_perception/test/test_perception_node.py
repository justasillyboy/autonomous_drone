"""Exercise the ROS shell's startup and frame callback, including Node.handle ownership.

Use rclpy itself under colcon; on developer hosts without ROS, use a small boundary double
whose inherited handle has the same context-manager contract as rclpy's Node.
"""

import contextlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def ros_boundary(monkeypatch):
    try:
        import rclpy
    except ImportError:

        class Node:
            @property
            def handle(self):
                return contextlib.nullcontext()

            def __init__(self, name):
                # rclpy uses this inherited property while initializing a Node.
                with self.handle:
                    self.name = name

            def declare_parameter(self, name, default):
                return SimpleNamespace(value=default)

            def create_publisher(self, *_args):
                return SimpleNamespace(publish=lambda msg: None, get_subscription_count=lambda: 0)

            def create_subscription(self, *_args):
                return None

            def get_logger(self):
                return SimpleNamespace(info=lambda msg: None)

            def get_clock(self):
                return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=2_000_000_000))

            def destroy_node(self):
                pass

        for name, attrs in {
            "rclpy": {},
            "rclpy.node": {"Node": Node},
            "rclpy.executors": {"ExternalShutdownException": RuntimeError},
            "rclpy.qos": {
                "QoSProfile": lambda **kwargs: kwargs,
                "ReliabilityPolicy": SimpleNamespace(RELIABLE=1),
                "qos_profile_sensor_data": object(),
            },
            "sensor_msgs": {},
            "sensor_msgs.msg": {"Image": SimpleNamespace, "CompressedImage": SimpleNamespace},
            "std_msgs": {},
            "std_msgs.msg": {
                "Header": lambda: SimpleNamespace(
                    frame_id="", stamp=SimpleNamespace(sec=0, nanosec=0)
                )
            },
            "uav_interfaces": {},
            "uav_interfaces.msg": {"Detection": SimpleNamespace, "Detections": SimpleNamespace},
        }.items():
            module = ModuleType(name)
            module.__dict__.update(attrs)
            monkeypatch.setitem(sys.modules, name, module)
        yield
    else:
        rclpy.init()
        try:
            yield
        finally:
            rclpy.shutdown()


def test_startup_and_image_processing_preserve_the_ros_node_handle(ros_boundary, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "uav_perception" / "perception_node.py"
    spec = importlib.util.spec_from_file_location("perception_shell_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    declare = module.Node.declare_parameter

    def parameter(self, name, default, *args, **kwargs):
        return declare(self, name, "test.onnx" if name == "weights" else default, *args, **kwargs)

    monkeypatch.setattr(module.Node, "declare_parameter", parameter)
    monkeypatch.setattr(
        module, "load_backend", lambda *_, **__: SimpleNamespace(infer=lambda frame: [])
    )
    node = module.PerceptionNode()
    try:
        # This is also required by rclpy when creating publishers and subscriptions.
        with node.handle:
            pass
        published = []
        node.pub = SimpleNamespace(publish=published.append)
        node.pub_debug = SimpleNamespace(get_subscription_count=lambda: 0)
        from sensor_msgs.msg import Image

        msg = module.fill_image_msg(Image(), np.zeros((48, 64, 3), np.uint8))
        from std_msgs.msg import Header

        msg.header = Header()
        msg.header.frame_id = "downcam"
        msg.header.stamp.sec = 12
        node.on_image(msg)
        assert len(published) == 1
        out = published[0]
        assert (out.width, out.height, out.detections) == (64, 48, [])
        assert out.header.frame_id == "downcam" and out.header.stamp.sec == 12
        with node.handle:
            pass
    finally:
        node.destroy_node()


@pytest.fixture
def perception_node(ros_boundary, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "uav_perception" / "perception_node.py"
    spec = importlib.util.spec_from_file_location("perception_recovery_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    declare = module.Node.declare_parameter

    def parameter(self, name, default, *args, **kwargs):
        return declare(self, name, "test.onnx" if name == "weights" else default, *args, **kwargs)

    monkeypatch.setattr(module.Node, "declare_parameter", parameter)
    monkeypatch.setattr(
        module, "load_backend", lambda *_, **__: SimpleNamespace(infer=lambda frame: [])
    )
    node = module.PerceptionNode()
    published, warnings = [], []
    node.pub = SimpleNamespace(publish=published.append)
    node.pub_debug = SimpleNamespace(get_subscription_count=lambda: 0)
    monkeypatch.setattr(
        node,
        "get_logger",
        lambda: SimpleNamespace(warn=lambda message, **kwargs: warnings.append((message, kwargs))),
    )
    try:
        yield node, published, warnings
    finally:
        node.destroy_node()


def test_remote_failure_drops_frame_and_next_frame_recovers(perception_node, monkeypatch):
    from std_msgs.msg import Header
    from uav_edge.remote.client import RemoteError

    node, published, warnings = perception_node
    outcomes = iter([RemoteError("link timed out"), []])

    def infer(frame):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(node.pipeline.backend, "infer", infer)
    frame = np.zeros((48, 64, 3), np.uint8)
    first, second = Header(), Header()
    first.stamp.sec, second.stamp.sec = 12, 13
    first.frame_id = second.frame_id = "downcam"
    node.process_frame(frame, first)
    assert published == []
    assert len(warnings) == 1 and warnings[0][1]["throttle_duration_sec"] == 2.0
    node.process_frame(frame, second)
    assert len(published) == 1
    assert published[0].header.stamp.sec == 13
    assert published[0].header.frame_id == "downcam"
    assert published[0].detections == []


def test_unexpected_inference_error_is_not_suppressed(perception_node, monkeypatch):
    from std_msgs.msg import Header

    node, published, _warnings = perception_node

    def infer(frame):
        raise ValueError("invalid model output")

    monkeypatch.setattr(node.pipeline.backend, "infer", infer)
    with pytest.raises(ValueError, match="invalid model output"):
        node.process_frame(np.zeros((48, 64, 3), np.uint8), Header())
    assert published == []
