from pathlib import Path

import cv2
import numpy as np
import pytest
from uav_edge.hailo_compile import calibration_set, end_nodes

ASSET = Path(__file__).resolve().parents[2] / "assets" / "yolo11s-seg_synth_export-2026-04-24.onnx"


def test_calibration_set_is_letterboxed_rgb(tmp_path):
    paths = []
    for k in range(10):
        img = np.zeros((60, 80, 3), np.uint8)
        img[..., 2] = 200  # red in BGR
        p = tmp_path / f"{k}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    calib = calibration_set(paths, (64, 64), n=4)
    assert calib.shape == (4, 64, 64, 3) and calib.dtype == np.uint8  # frames 0, 2, 4, 6
    assert calib[0, 32, 32, 0] == 200 and calib[0, 0, 0, 0] == 114  # RGB, grey padding
    with pytest.raises(ValueError):
        calibration_set([tmp_path / "missing.png"], (64, 64))


@pytest.mark.skipif(not ASSET.exists(), reason="needs scripts/fetch_assets.sh")
def test_end_nodes_of_the_real_export():
    onnx = pytest.importorskip("onnx")
    nodes = end_nodes(onnx.load(str(ASSET)))
    assert len(nodes) == 10
    assert nodes[:3] == [
        "/model.23/cv2.0/cv2.0.2/Conv",
        "/model.23/cv3.0/cv3.0.2/Conv",
        "/model.23/cv4.0/cv4.0.2/Conv",
    ]


def test_end_nodes_need_the_yolo_head():
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g", [x], [x])
    with pytest.raises(ValueError, match="9 head"):
        end_nodes(helper.make_model(graph))


@pytest.fixture
def compilation_boundary(tmp_path, monkeypatch):
    """Keep ONNX loading/head selection real; replace the unavailable licensed DFC."""
    import sys
    from types import SimpleNamespace

    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])
    pred = helper.make_tensor_value_info("head0_2", TensorProto.FLOAT, [1, 3, 64, 64])
    proto = helper.make_tensor_value_info("proto", TensorProto.FLOAT, [1, 3, 64, 64])
    nodes = [
        helper.make_node(
            "Identity",
            ["images"],
            [f"head{stride}_{kind}"],
            name=f"/model.23/cv{kind}.{stride}/cv{kind}.{stride}.2/Conv",
        )
        for stride in range(3)
        for kind in (2, 3, 4)
    ]
    nodes.append(helper.make_node("Identity", ["images"], ["proto"], name="proto"))
    path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(helper.make_graph(nodes, "heads", [x], [pred, proto])), path)

    class Compiler:
        def __init__(self, hw_arch):
            self.arch = hw_arch

        def translate_onnx_model(self, path, name, **kwargs):
            pass

        def load_model_script(self, script):
            pass

        def optimize(self, calib):
            pass

        def compile(self):
            return f"compiled for {self.arch}".encode()

    monkeypatch.setitem(sys.modules, "hailo_sdk_client", SimpleNamespace(ClientRunner=Compiler))
    return path, np.zeros((1, 64, 64, 3), np.uint8), tmp_path / "model.hef"


def test_compiler_defaults_to_the_supplied_ai_hat_2(compilation_boundary):
    from uav_edge.hailo_compile import compile_hef

    source, calib, out = compilation_boundary
    assert compile_hef(source, calib, out) == out
    assert out.read_bytes() == b"compiled for hailo10h"


@pytest.mark.parametrize("arch", ["hailo8l", "hailo8"])
def test_compiler_can_explicitly_target_earlier_hardware(compilation_boundary, arch):
    from uav_edge.hailo_compile import compile_hef

    source, calib, out = compilation_boundary
    compile_hef(source, calib, out, hw_arch=arch)
    assert out.read_bytes() == f"compiled for {arch}".encode()


def test_unknown_architecture_fails_before_optional_compiler_import(tmp_path, monkeypatch):
    import sys

    from uav_edge.hailo_compile import compile_hef

    monkeypatch.setitem(sys.modules, "hailo_sdk_client", None)
    with pytest.raises(ValueError, match="architecture"):
        compile_hef(
            tmp_path / "absent.onnx", np.zeros((1,)), tmp_path / "out.hef", hw_arch="unknown"
        )
