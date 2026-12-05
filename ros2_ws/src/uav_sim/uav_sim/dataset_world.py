"""Standalone native-segmentation training scenes, separate from flight worlds."""

from __future__ import annotations

import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

from uav_sim.field import TARGET_PLINTH_M
from uav_sim.scenario import make_scenario
from uav_sim.world import CAM_H, CAM_HFOV_RAD, CAM_W, build_world, helipad_texture


def _child(parent, tag, text=None, **attributes):
    result = ET.SubElement(parent, tag, attributes)
    if text is not None:
        result.text = str(text)
    return result


def _annotate(model, label):
    plugin = _child(model, "plugin", filename="gz-sim-label-system", name="gz::sim::systems::Label")
    _child(plugin, "label", label)


def write_capture_world(seed: int, out: Path) -> Path:
    """Seeded labelled world; use training seeds >=1000, retain any existing attempt."""
    if type(seed) is not int or seed < 1000:
        raise ValueError("training seed must be an integer >=1000, separate from evaluation seeds")
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"refusing to replace a capture scene: {out}")
    scenario = make_scenario(seed, fixed_layout=False)
    tree = build_world(scenario)
    world = tree.getroot().find("world")
    for include in world.findall("include"):
        world.remove(include)  # no drone/FC/camera hardware or ArduPilot dependency
    for model in world.findall("model"):
        if model.attrib["name"].startswith("target_"):
            # Panoptic rendering groups by top-level model and assumes one class
            # per group. Keep the unlabelled plinth and labelled disc in separate
            # top-level models, retaining the exact source poses and geometry.
            link = model.find("link")
            disc = link.find("visual[@name='disc_visual']")
            link.remove(disc)
            surface = _child(world, "model", name=f"labelled_{model.attrib['name']}")
            _child(surface, "static", "true")
            _child(surface, "pose", model.findtext("pose"))
            surface_link = _child(surface, "link", name="link")
            surface_link.append(disc)
            _annotate(surface, 1)
        elif model.attrib["name"] == "helipad":
            _annotate(model, 3)

    # A separate labelled semicircle surface supplies the third ML class, without
    # changing competition layout/mission definitions or labelling its dark plinth.
    semi_x, semi_y = 3.0, 3.0
    semi = _child(world, "model", name="training_semicircle")
    _child(semi, "static", "true")
    _child(semi, "pose", f"{semi_x} {semi_y} {TARGET_PLINTH_M} 0 0 0")
    visual = _child(_child(semi, "link", name="link"), "visual", name="semicircle")
    _child(_child(_child(visual, "geometry"), "mesh"), "uri", "semicircle.obj")
    material = _child(visual, "material")
    _child(material, "ambient", "0.9 0.05 0.05 1")
    _child(material, "diffuse", "0.9 0.05 0.05 1")
    _annotate(semi, 2)

    rng = random.Random(seed ^ 0xCAE)
    focal_points = [(t.x, t.y) for t in scenario.layout.targets] + [
        (semi_x, semi_y),
        (scenario.layout.helipad_x, scenario.layout.helipad_y),
    ]
    focal = focal_points[(seed - 1000) % len(focal_points)]
    pose = [
        focal[0] + rng.uniform(-0.3, 0.3),
        focal[1] + rng.uniform(-0.3, 0.3),
        rng.uniform(2, 4.5),
        0.0,
        math.pi / 2 + rng.uniform(-0.1, 0.1),
        rng.uniform(-math.pi, math.pi),
    ]
    pose_text = " ".join(f"{value:.9f}" for value in pose)
    camera_model = _child(world, "model", name="capture_camera")
    _child(camera_model, "static", "true")
    _child(camera_model, "pose", pose_text)
    camera_link = _child(camera_model, "link", name="link")
    sensor = _child(camera_link, "sensor", name="training_camera", type="segmentation")
    _child(sensor, "topic", "training_segmentation")
    _child(sensor, "update_rate", "1")
    _child(sensor, "always_on", "true")
    camera = _child(sensor, "camera")
    _child(camera, "segmentation_type", "instance")
    _child(camera, "horizontal_fov", CAM_HFOV_RAD)
    image = _child(camera, "image")
    _child(image, "width", CAM_W)
    _child(image, "height", CAM_H)
    clip = _child(camera, "clip")
    _child(clip, "near", "0.1")
    _child(clip, "far", "100")
    _child(_child(camera, "save", enabled="true"), "path", "native")

    out.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out / "helipad.png"), helipad_texture()):
        raise OSError("could not write the helipad texture")
    vertices = ["v 0 0 0"]
    vertices += [
        f"v {0.3 * math.cos(i * math.pi / 32):.9f} {0.3 * math.sin(i * math.pi / 32):.9f} 0"
        for i in range(33)
    ]
    faces = [f"f 1//1 {i + 2}//1 {i + 3}//1" for i in range(32)]
    # Supply the material and upward normals explicitly for the flat OBJ mesh.
    (out / "semicircle.mtl").write_text(
        "newmtl target_red\nKa 0.9 0.05 0.05\nKd 0.9 0.05 0.05\nKs 0 0 0\n"
    )
    (out / "semicircle.obj").write_text(
        "\n".join(["mtllib semicircle.mtl", *vertices, "vn 0 0 1", "usemtl target_red", *faces])
        + "\n"
    )
    metadata = {
        "seed": seed,
        "domain": "gazebo_ground_truth",
        "camera_pose": [float(value) for value in pose_text.split()],
        "focal_point": focal,
        "class_sensor_labels": {"circle": 1, "semicircle": 2, "H_landing": 3},
        "width": CAM_W,
        "height": CAM_H,
        "horizontal_fov": CAM_HFOV_RAD,
        "save_path": "native",
    }
    (out / "capture.json").write_text(json.dumps(metadata, indent=2) + "\n")
    ET.indent(tree)
    destination = out / "training.sdf"
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return destination
