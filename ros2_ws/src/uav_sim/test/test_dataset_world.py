import json
import math
import xml.etree.ElementTree as ET

import pytest


def test_training_world_is_deterministic_and_has_no_autopilot(tmp_path):
    from uav_sim.dataset_world import write_capture_world

    a = write_capture_world(1000, tmp_path / "a")
    b = write_capture_world(1000, tmp_path / "b")
    assert a.read_bytes() == b.read_bytes()
    assert (a.parent / "capture.json").read_bytes() == (b.parent / "capture.json").read_bytes()
    root = ET.parse(a).getroot()
    assert not root.findall(".//include")
    sensor = root.find(".//sensor[@type='segmentation']")
    assert sensor is not None
    assert sensor.findtext("camera/segmentation_type") == "instance"
    assert sensor.findtext("camera/image/width") == "640"
    assert sensor.findtext("camera/image/height") == "480"
    assert sensor.find("camera/save").attrib["enabled"] == "true"
    assert sensor.findtext("camera/save/path") == "native"
    pose = [float(x) for x in root.findtext(".//model[@name='capture_camera']/pose").split()]
    assert 2 <= pose[2] <= 4.5
    assert -math.sin(pose[4]) < -0.98  # optical forward axis points down
    metadata = json.loads((a.parent / "capture.json").read_text())
    assert metadata["seed"] == 1000 and metadata["domain"] == "gazebo_ground_truth"
    assert metadata["camera_pose"] == pose


def test_only_target_surfaces_receive_the_declared_semantic_classes(tmp_path):
    from uav_sim.dataset_world import write_capture_world

    path = write_capture_world(1001, tmp_path / "scene")
    root = ET.parse(path).getroot()
    annotations = []
    # Panoptic instance grouping assumes all visuals of a top-level model have
    # the same label. Each labelled model contains just the target surface.
    for model in root.findall("world/model"):
        for plugin in model.findall("plugin[@filename='gz-sim-label-system']"):
            visuals = model.findall("link/visual")
            assert len(visuals) == 1
            annotations.append((visuals[0].attrib["name"], int(plugin.findtext("label"))))
    assert sum(label == 1 for _, label in annotations) == 5
    assert [(name, label) for name, label in annotations if label == 2] == [("semicircle", 2)]
    assert [(name, label) for name, label in annotations if label == 3] == [("pad_visual", 3)]
    assert all(name == "disc_visual" for name, label in annotations if label == 1)
    assert (path.parent / "semicircle.obj").is_file()
    assert (path.parent / "helipad.png").is_file()


@pytest.mark.parametrize("seed", [-1, 100, 999, True, 1.5])
def test_invalid_training_seed_rejects_without_writes(tmp_path, seed):
    from uav_sim.dataset_world import write_capture_world

    out = tmp_path / "scene"
    with pytest.raises(ValueError):
        write_capture_world(seed, out)
    assert not out.exists()


def test_existing_capture_scene_is_never_replaced(tmp_path):
    from uav_sim.dataset_world import write_capture_world

    out = tmp_path / "scene"
    path = write_capture_world(1000, out)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_capture_world(1001, out)
    assert path.read_bytes() == before
