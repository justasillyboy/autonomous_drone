"""Seeded procedural scenes and faithful YOLO-seg labels, without training dependencies.

This is a new generator, not a reproduction of the historical training dataset.
All objects are connected, hole-free and spatially separated so one polygon can
represent each visible instance exactly at image resolution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = ("circle", "semicircle", "H_landing")
_COLOURS_BGR = ((27, 42, 252), (55, 255, 250), (251, 0, 60))
_MIN_WIDTH, _MIN_HEIGHT = 192, 128


@dataclass(frozen=True, slots=True, eq=False)
class Instance:
    """One visible object; its read-only boolean mask includes the whole pad surface."""

    class_id: int
    mask: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class Scene:
    """Read-only BGR uint8 image and full-resolution instance masks."""

    image: np.ndarray
    instances: tuple[Instance, ...]


def _integer(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _rotated_points(points: list[tuple[float, float]], centre: tuple[int, int], angle: float):
    radians = np.deg2rad(angle)
    rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    return np.rint(np.asarray(points) @ rotation.T + centre).astype(np.int32)


def make_scene(seed: int, width: int = 640, height: int = 480) -> Scene:
    """Render three coloured circles, a filled semicircle and a marked square pad.

    Five shuffled cells in a 3-by-2 grid bound placement without rejection loops.
    A canvas smaller than 192 by 128 cannot support this layout and is rejected.
    Lighting and noise affect appearance only; no spatial transform follows masks.
    Reproduction is within the same NumPy/OpenCV versions.
    """
    seed = _integer("seed", seed, 0)
    width = _integer("width", width, 1)
    height = _integer("height", height, 1)
    if width < _MIN_WIDTH or height < _MIN_HEIGHT:
        raise ValueError("canvas must be at least 192 by 128 pixels for nonoverlapping placement")
    rng = np.random.default_rng(seed)
    floor = rng.uniform(110, 170) + rng.uniform(-18, 18, size=3)
    image = np.broadcast_to(floor, (height, width, 3)).astype(np.uint8).copy()
    cells = rng.permutation(6)[:5]
    cell_width, cell_height = width / 3, height / 2
    instances = []
    for index, cell in enumerate(cells):
        cx = int((cell % 3 + 0.5 + rng.uniform(-0.06, 0.06)) * cell_width)
        cy = int((cell // 3 + 0.5 + rng.uniform(-0.06, 0.06)) * cell_height)
        radius = int(min(cell_width, cell_height) * rng.uniform(0.22, 0.28))
        mask = np.zeros((height, width), dtype=np.uint8)
        class_id = 0 if index < 3 else index - 2
        if class_id == 0:
            cv2.circle(mask, (cx, cy), radius, 1, -1)
        elif class_id == 1:
            cv2.ellipse(mask, (cx, cy), (radius, radius), float(rng.uniform(0, 360)), 0, 180, 1, -1)
        else:
            angle = float(rng.uniform(-45, 45))
            square = _rotated_points(
                [(-radius, -radius), (radius, -radius), (radius, radius), (-radius, radius)],
                (cx, cy),
                angle,
            )
            cv2.fillPoly(mask, [square], 1)
        visible = mask.astype(bool)
        if class_id < 2:
            colour = np.asarray(_COLOURS_BGR[index if index < 3 else rng.integers(3)])
            image[visible] = np.clip(colour * rng.uniform(0.90, 1.04), 0, 255).astype(np.uint8)
        else:
            image[visible] = int(rng.integers(55, 91))
            white = (int(rng.integers(225, 249)),) * 3
            thickness = max(1, radius // 10)
            cv2.circle(image, (cx, cy), int(radius * 0.72), white, thickness)
            for endpoints in [
                [(-0.20, -0.32), (-0.20, 0.32)],
                [(0.20, -0.32), (0.20, 0.32)],
                [(-0.20, 0), (0.20, 0)],
            ]:
                points = _rotated_points(
                    [(x * radius, y * radius) for x, y in endpoints], (cx, cy), angle
                )
                cv2.line(image, tuple(points[0]), tuple(points[1]), white, thickness)
        visible.setflags(write=False)
        instances.append(Instance(class_id, visible))
    # Shared photometric operations leave every foreground boundary in place.
    horizontal = np.linspace(-0.5, 0.5, width, dtype=np.float32)[None, :]
    vertical = np.linspace(-0.5, 0.5, height, dtype=np.float32)[:, None]
    light = rng.uniform(0.90, 1.08) + horizontal * rng.uniform(-0.18, 0.18)
    light = light + vertical * rng.uniform(-0.18, 0.18)
    noise = rng.normal(0, 2, size=image.shape)
    image = np.clip(image * light[..., None] + noise, 0, 255).astype(np.uint8)
    image.setflags(write=False)
    return Scene(image, tuple(instances))


def _label_text(scene: Scene) -> str:
    height, width = scene.image.shape[:2]
    lines = []
    for instance in scene.instances:
        contours, hierarchy = cv2.findContours(
            instance.mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if len(contours) != 1 or hierarchy[0, 0, 3] != -1 or len(contours[0]) < 3:
            raise ValueError("an instance must have one nonempty, hole-free polygon")
        xy = contours[0].reshape(-1, 2) / (width, height)
        coordinates = " ".join(f"{coordinate:.9f}" for coordinate in xy.ravel())
        lines.append(f"{instance.class_id} {coordinates}")
    return "\n".join(lines) + "\n"


def write_dataset(out: Path, count: int, first_seed: int = 0) -> dict:
    """Write a new PNG/YOLO-seg dataset and provenance manifest.

    The destination must be absent or empty, including for repeat invocations
    with the same seed range. Interrupted writes remain visibly incomplete and
    must be inspected or removed before rerunning; manifest.json is written last.
    """
    count = _integer("count", count, 1)
    first_seed = _integer("first_seed", first_seed, 0)
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"refusing to overwrite or merge a nonempty dataset: {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir()
    (out / "labels").mkdir()
    manifest = {
        "generator": "uav_ml.synth",
        "generator_version": 1,
        "domain": "procedural_synthetic",
        "class_names": list(CLASS_NAMES),
        "width": 640,
        "height": 480,
        "first_seed": first_seed,
        "count": count,
        "numpy_version": np.__version__,
        "opencv_version": cv2.__version__,
        "samples": [],
    }
    for seed in range(first_seed, first_seed + count):
        scene = make_scene(seed)
        encoded, png = cv2.imencode(".png", scene.image)
        if not encoded:
            raise OSError(f"could not encode synthetic scene {seed}")
        image_bytes = png.tobytes()
        label_bytes = _label_text(scene).encode("utf-8")
        image_name = f"images/synthetic_{seed}.png"
        label_name = f"labels/synthetic_{seed}.txt"
        for name, contents in [(image_name, image_bytes), (label_name, label_bytes)]:
            with (out / name).open("xb") as handle:
                handle.write(contents)
        manifest["samples"].append(
            {
                "seed": seed,
                "image": image_name,
                "label": label_name,
                "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
                "label_sha256": hashlib.sha256(label_bytes).hexdigest(),
            }
        )
    with (out / "manifest.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--first-seed", default=0, type=int)
    args = parser.parse_args()
    try:
        write_dataset(args.out, args.count, args.first_seed)
    except (ValueError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
