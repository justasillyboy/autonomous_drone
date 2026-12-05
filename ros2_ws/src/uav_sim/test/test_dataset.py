"""Gazebo's saved BGR map must preserve instance identity and visible geometry."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from uav_ml.labels import read_label_file


def _maps():
    labels = np.zeros((32, 40, 3), np.uint8)
    labels[2:8, 3:10] = (1, 0, 1)  # circle, instance 1
    labels[11:18, 3:10] = (1, 1, 1)  # circle, instance 257
    labels[2:9, 20:27] = (2, 0, 1)  # semicircle class
    labels[21:29, 29:40] = (3, 0, 1)  # landing class, clipped at right border
    return labels


def test_native_map_instance_ids_and_class_mapping_round_trip(tmp_path):
    from uav_sim.dataset import label_text

    labels = _maps()
    path = tmp_path / "labels.txt"
    path.write_text(label_text(labels))
    instances = read_label_file(path, 40, 32)
    assert [x.class_id for x in instances] == [0, 0, 1, 2]
    expected = [np.zeros((32, 40), np.uint8) for _ in range(4)]
    expected[0][2:8, 3:10] = 1
    expected[1][11:18, 3:10] = 1
    expected[2][2:9, 20:27] = 1
    expected[3][21:29, 29:40] = 1
    for actual, mask in zip(instances, expected, strict=True):
        np.testing.assert_array_equal(actual.mask, mask)


@pytest.mark.parametrize("kind", ["hole", "disconnected", "tiny", "unknown"])
def test_unrepresentable_or_unknown_instance_rejects(kind):
    from uav_sim.dataset import label_text

    labels = np.zeros((16, 16, 3), np.uint8)
    labels[2:12, 2:12] = (1, 0, 1)
    if kind == "hole":
        labels[5:8, 5:8] = 0
    elif kind == "disconnected":
        labels[6:8, :] = 0
    elif kind == "tiny":
        labels[:] = 0
        labels[2, 2] = (1, 0, 1)
    else:
        labels[2:12, 2:12, 0] = 4
    with pytest.raises(ValueError):
        label_text(labels)


@pytest.mark.parametrize(
    "labels", [np.zeros((8, 8), np.uint8), np.zeros((8, 8, 4), np.uint8), np.zeros((8, 8, 3))]
)
def test_invalid_map_contract_rejects(labels):
    from uav_sim.dataset import label_text

    with pytest.raises(ValueError):
        label_text(labels)


def test_background_only_map_is_an_explicit_negative():
    from uav_sim.dataset import label_text

    assert label_text(np.zeros((8, 8, 3), np.uint8)) == ""


def _native_pair(root: Path, labels=None, counter=0):
    root.mkdir(exist_ok=True)
    image = root / f"image_{counter:07d}.png"
    label = root / f"labels_{counter:07d}.png"
    assert cv2.imwrite(str(image), np.full((32, 40, 3), (10, 20, 30), np.uint8))
    assert cv2.imwrite(str(label), _maps() if labels is None else labels)
    return image, label


def test_export_keeps_native_pixels_and_audited_domain_contract(tmp_path):
    from uav_sim.dataset import export_sample

    image, label = _native_pair(tmp_path / "native")
    out = tmp_path / "domain"
    row = export_sample(image, label, out, "gazebo_1000")
    assert row["image"] == "images/gazebo_1000.png"
    assert row["label"] == "labels/gazebo_1000.txt"
    assert row["image_sha256"] == hashlib.sha256(image.read_bytes()).hexdigest()
    assert row["label_sha256"] == hashlib.sha256((out / row["label"]).read_bytes()).hexdigest()
    assert (out / row["native_map"]).read_bytes() == label.read_bytes()
    assert (out / row["image"]).read_bytes() == image.read_bytes()
    assert row["instances_by_class"] == {"circle": 2, "semicircle": 1, "H_landing": 1}
    before = (out / row["image"]).read_bytes()
    with pytest.raises(FileExistsError):
        export_sample(image, label, out, "gazebo_1000")
    assert (out / row["image"]).read_bytes() == before


@pytest.mark.parametrize("problem", ["counter", "dimensions", "name"])
def test_export_rejects_mismatched_native_pair_before_writes(tmp_path, problem):
    from uav_sim.dataset import export_sample

    image, label = _native_pair(tmp_path / "native")
    name = "gazebo_1000"
    if problem == "counter":
        label = label.rename(label.with_name("labels_0000001.png"))
    elif problem == "dimensions":
        assert cv2.imwrite(str(label), np.zeros((16, 16, 3), np.uint8))
    else:
        name = "../escape"
    out = tmp_path / "domain"
    with pytest.raises(ValueError):
        export_sample(image, label, out, name)
    assert not out.exists()
