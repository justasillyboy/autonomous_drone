"""Opt-in renderer acceptance: run sequentially inside the reviewed Gazebo image."""

import os
import shutil

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("UAV_NATIVE_RENDER_TESTS") != "1" or shutil.which("gz") is None,
    reason="native Gazebo acceptance is explicit and runs outside active flight batches",
)


@pytest.mark.parametrize("seed,semantic", [(1000, 1), (1005, 2), (1006, 3)])
def test_native_camera_saves_visible_surface_labels_without_an_external_subscriber(
    tmp_path, seed, semantic
):
    from uav_sim.capture_dataset import _pairs, render_scene
    from uav_sim.dataset_world import write_capture_world

    world = write_capture_world(seed, tmp_path / "scene")
    render_scene(world)
    image, labels = _pairs(world.parent)[-1]
    rgb = cv2.imread(str(image))
    mask = cv2.imread(str(labels))
    assert rgb.shape == mask.shape == (480, 640, 3)
    assert np.count_nonzero(mask[:, :, 0] == semantic) > 100, "focal surface must be labelled"
    assert set(np.unique(mask[:, :, 0])) <= {0, 1, 2, 3}
    if semantic == 2:
        b, g, r = np.median(rgb[mask[:, :, 0] == 2], axis=0)
        assert r > 3 * max(b, g), "semicircle must retain its declared red material"
