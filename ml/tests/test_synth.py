"""Procedural data must remain reproducible, labelled and safe to write."""

import hashlib
import json
import random
import subprocess
import sys
from dataclasses import FrozenInstanceError

import cv2
import numpy as np
import pytest
from uav_ml import synth
from uav_ml.labels import read_label_file


def test_scene_reproduces_without_advancing_global_rng():
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    first = synth.make_scene(17, width=240, height=160)
    second = synth.make_scene(17, width=240, height=160)
    np.testing.assert_array_equal(first.image, second.image)
    assert [item.class_id for item in first.instances] == [0, 0, 0, 1, 2]
    for left, right in zip(first.instances, second.instances, strict=True):
        np.testing.assert_array_equal(left.mask, right.mask)
    current_state = np.random.get_state()
    assert numpy_state[0] == current_state[0]
    np.testing.assert_array_equal(numpy_state[1], current_state[1])
    assert numpy_state[2:] == current_state[2:]
    assert random.getstate() == python_state
    assert not np.array_equal(first.image, synth.make_scene(18, 240, 160).image)


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_scene_masks_are_visible_disjoint_and_have_expected_colours(seed):
    scene = synth.make_scene(seed, width=192, height=128)
    assert scene.image.shape == (128, 192, 3)
    assert scene.image.dtype == np.uint8
    occupied = np.zeros((128, 192), dtype=bool)
    for instance in scene.instances:
        assert instance.mask.shape == (128, 192)
        assert instance.mask.dtype == np.bool_
        assert instance.mask.sum() >= 30
        assert not np.any(occupied & instance.mask)
        occupied |= instance.mask
        contours, hierarchy = cv2.findContours(
            instance.mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        assert len(contours) == 1  # One polygon, without a hole or detached foreground.
        assert hierarchy[0, 0, 3] == -1
    red, yellow, blue = [np.median(scene.image[item.mask], axis=0) for item in scene.instances[:3]]
    assert red[2] > red[0] + 60 and red[2] > red[1] + 60
    assert min(yellow[1:]) > yellow[0] + 60
    assert blue[0] > blue[1] + 60 and blue[0] > blue[2] + 60
    pad = scene.image[scene.instances[-1].mask]
    assert pad.mean(axis=1).max() - pad.mean(axis=1).min() > 80


def test_scene_records_and_arrays_are_read_only():
    scene = synth.make_scene(0, 192, 128)
    with pytest.raises(FrozenInstanceError):
        scene.instances = ()
    with pytest.raises(FrozenInstanceError):
        scene.instances[0].class_id = 2
    with pytest.raises(ValueError):
        scene.image[0, 0] = 0
    with pytest.raises(ValueError):
        scene.instances[0].mask[0, 0] = True


@pytest.mark.parametrize(
    ("seed", "width", "height"),
    [
        (-1, 640, 480),
        (0, 0, 480),
        (0, 640, -1),
        (0, 32, 32),
        (0, 191, 128),
        (0, 192, 127),
        (1.5, 640, 480),
        (True, 640, 480),
        (0, 640.5, 480),
    ],
)
def test_invalid_scene_arguments_fail_clearly(seed, width, height):
    with pytest.raises(ValueError):
        synth.make_scene(seed, width, height)


def test_dataset_labels_roundtrip_exactly_and_manifest_identifies_files(tmp_path):
    out = tmp_path / "synthetic"
    manifest = synth.write_dataset(out, count=2, first_seed=7)
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert manifest["generator"] == "uav_ml.synth"
    assert manifest["generator_version"] == 1
    assert manifest["class_names"] == ["circle", "semicircle", "H_landing"]
    assert (manifest["width"], manifest["height"]) == (640, 480)
    assert (manifest["first_seed"], manifest["count"]) == (7, 2)
    assert [sample["seed"] for sample in manifest["samples"]] == [7, 8]
    for sample in manifest["samples"]:
        scene = synth.make_scene(sample["seed"])
        stem = f"synthetic_{sample['seed']}"
        assert sample["image"] == f"images/{stem}.png"
        assert sample["label"] == f"labels/{stem}.txt"
        image_path, label_path = out / sample["image"], out / sample["label"]
        np.testing.assert_array_equal(cv2.imread(str(image_path)), scene.image)
        for path, key in [(image_path, "image_sha256"), (label_path, "label_sha256")]:
            assert sample[key] == hashlib.sha256(path.read_bytes()).hexdigest()
        labels = read_label_file(label_path, width=640, height=480)
        assert len(labels) == len(scene.instances)
        for expected, actual in zip(scene.instances, labels, strict=True):
            assert actual.class_id == expected.class_id
            np.testing.assert_array_equal(actual.mask, expected.mask)
        for line in label_path.read_text().splitlines():
            fields = line.split()
            assert len(fields) >= 7 and len(fields) % 2 == 1
            assert all(0 <= float(value) <= 1 for value in fields[1:])


def test_dataset_reproduction_is_byte_identical(tmp_path):
    synth.write_dataset(tmp_path / "first", 1, 4)
    synth.write_dataset(tmp_path / "second", 1, 4)
    for path in (tmp_path / "first").rglob("*"):
        if path.is_file():
            assert (
                path.read_bytes()
                == (tmp_path / "second" / path.relative_to(tmp_path / "first")).read_bytes()
            )


@pytest.mark.parametrize("first_seed", [0, 100])
def test_writer_refuses_existing_manifest_without_changing_it(tmp_path, first_seed):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text('{"existing": true}')
    with pytest.raises(FileExistsError):
        synth.write_dataset(tmp_path, 1, first_seed)
    assert manifest_path.read_text() == '{"existing": true}'
    assert list(tmp_path.iterdir()) == [manifest_path]


def test_writer_refuses_orphan_files(tmp_path):
    existing = tmp_path / "images"
    existing.mkdir()
    (existing / "synthetic_0.png").write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        synth.write_dataset(tmp_path, 1)
    assert (existing / "synthetic_0.png").read_bytes() == b"keep me"
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize(("count", "first_seed"), [(0, 0), (-1, 0), (1, -1), (1.5, 0)])
def test_writer_rejects_invalid_range_before_creating_output(tmp_path, count, first_seed):
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        synth.write_dataset(out, count, first_seed)
    assert not out.exists()


def test_module_cli_writes_readable_dataset_without_importing_torch(tmp_path):
    out = tmp_path / "cli"
    command = (
        "import runpy, sys; runpy.run_module('uav_ml.synth', run_name='__main__'); "
        "assert 'torch' not in sys.modules and 'ultralytics' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", command, "--out", str(out), "--count", "1", "--first-seed", "3"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert len(read_label_file(out / "labels/synthetic_3.txt", 640, 480)) == 5
