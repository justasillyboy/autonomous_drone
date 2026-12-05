"""Native Gazebo Sensors8 saved label-map PNGs to audited YOLO-seg samples.

OpenCV reads the saved map as BGR: B is the semantic label; G*256+R is the
instance id. Sensor labels 1/2/3 map to circle/semicircle/H_landing. Zero is
background. No inference or pose projection is used to create annotations.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = ("circle", "semicircle", "H_landing")


def label_text(label_map_bgr: np.ndarray) -> str:
    """Visible-instance polygons; reject masks a single YOLO polygon cannot encode."""
    if (
        label_map_bgr.dtype != np.uint8
        or label_map_bgr.ndim != 3
        or label_map_bgr.shape[2] != 3
        or min(label_map_bgr.shape[:2]) == 0
    ):
        raise ValueError("label map must be a nonempty HxWx3 uint8 BGR image")
    height, width = label_map_bgr.shape[:2]
    semantic = label_map_bgr[:, :, 0]
    instance = label_map_bgr[:, :, 1].astype(np.uint32) * 256 + label_map_bgr[:, :, 2]
    unknown = set(np.unique(semantic)) - {0, 1, 2, 3}
    if unknown:
        raise ValueError(f"unknown semantic labels: {sorted(unknown)}")
    lines = []
    for label in (1, 2, 3):
        for identity in np.unique(instance[semantic == label]):
            mask = ((semantic == label) & (instance == identity)).astype(np.uint8)
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if (
                len(contours) != 1
                or hierarchy[0, 0, 3] != -1
                or len(contours[0]) < 3
                or cv2.contourArea(contours[0]) <= 0
            ):
                raise ValueError(
                    f"instance {label}/{identity} needs one nonempty hole-free polygon"
                )
            # Assert the polygon is faithful before normalizing; no filled occlusion holes.
            reconstructed = np.zeros_like(mask)
            cv2.fillPoly(reconstructed, contours, 1)
            if not np.array_equal(mask, reconstructed):
                raise ValueError(f"instance {label}/{identity} does not round-trip as a polygon")
            normalized = contours[0].reshape(-1, 2) / (width, height)
            coordinates = " ".join(f"{value:.9f}" for value in normalized.ravel())
            lines.append(f"{label - 1} {coordinates}")
    return "\n".join(lines) + ("\n" if lines else "")


def export_sample(rgb_path: Path, map_path: Path, out: Path, name: str) -> dict:
    """Export one exact native counter pair; exclusive outputs retain interrupted attempts."""
    rgb_path, map_path, out = Path(rgb_path), Path(map_path), Path(out)
    image_counter = re.fullmatch(r"image_(\d+)\.png", rgb_path.name)
    map_counter = re.fullmatch(r"labels_(\d+)\.png", map_path.name)
    if not image_counter or not map_counter or image_counter[1] != map_counter[1]:
        raise ValueError("native image and label-map counters must match exactly")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("sample name must be a single safe filename stem")
    image = cv2.imread(str(rgb_path), cv2.IMREAD_UNCHANGED)
    labels = cv2.imread(str(map_path), cv2.IMREAD_UNCHANGED)
    if image is None or labels is None or image.shape != labels.shape:
        raise ValueError("native image and label map must decode with identical dimensions")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("native RGB image must be HxWx3 uint8")
    text = label_text(labels)
    image_bytes, native_bytes, label_bytes = (
        rgb_path.read_bytes(),
        map_path.read_bytes(),
        text.encode(),
    )
    names = {
        "image": f"images/{name}.png",
        "label": f"labels/{name}.txt",
        "native_map": f"native_masks/{name}.png",
    }
    if any((out / relative).exists() for relative in names.values()):
        raise FileExistsError(f"refusing to replace existing sample {name}")
    for key, contents in zip(names, (image_bytes, label_bytes, native_bytes), strict=True):
        target = out / names[key]
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(contents)
    counts = {class_name: 0 for class_name in CLASS_NAMES}
    for line in text.splitlines():
        counts[CLASS_NAMES[int(line.split()[0])]] += 1
    return names | {
        "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "label_sha256": hashlib.sha256(label_bytes).hexdigest(),
        "native_map_sha256": hashlib.sha256(native_bytes).hexdigest(),
        "native_counter": image_counter[1],
        "instances_by_class": counts,
    }
