"""Capture a bounded, audited Gazebo-only training domain. No inference or physical camera.

Run in the simulation image, without another heavy simulation workload:
    python -m uav_sim.capture_dataset --out /dataset --count 128 --first-seed 1000
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from uav_sim.dataset import CLASS_NAMES, export_sample, label_text
from uav_sim.dataset_world import write_capture_world

_STOP_GRACE_S = 5.0


class CaptureError(RuntimeError):
    """A retained external-renderer or capture failure."""


def _group_exists(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def _stop_renderer(process: subprocess.Popen) -> None:
    # The CLI can exit before its renderer descendants. Own the whole new session,
    # and decide escalation from the group, never just the launcher's return code.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGINT)
    deadline = time.monotonic() + _STOP_GRACE_S
    while True:
        process.poll()  # reap an exited launcher before probing its group
        try:
            group_alive = _group_exists(process.pid)
        except PermissionError:
            # Darwin can report EPERM for a zombie-only group if the leader
            # exits just after poll(). Reap it, then still check descendants.
            if process.poll() is None:
                raise
            group_alive = _group_exists(process.pid)
        if not group_alive:
            break
        if time.monotonic() >= deadline:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            break
        time.sleep(0.05)
    process.wait(timeout=5)


def _pairs(scene: Path) -> list[tuple[Path, Path]]:
    result = []
    for image in sorted((scene / "native/images").glob("image_*.png")):
        counter = re.fullmatch(r"image_(\d+)\.png", image.name)
        if counter:
            labels = scene / "native/labels_maps" / f"labels_{counter[1]}.png"
            if labels.is_file():
                rgb = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
                mask = cv2.imread(str(labels), cv2.IMREAD_UNCHANGED)
                if rgb is not None and mask is not None and rgb.shape == mask.shape:
                    result.append((image, labels))
    return result


def render_scene(world: Path, timeout_s: float = 60) -> dict:
    """Save paired frames with a live sensor subscription; reap both process groups."""
    world = Path(world).resolve()
    env = dict(os.environ)
    env["GZ_SIM_RESOURCE_PATH"] = (
        str(world.parent) + os.pathsep + env.get("GZ_SIM_RESOURCE_PATH", "")
    )
    env["GZ_PARTITION"] = f"uav-training-{os.getpid()}-{world.parent.name}"
    command = ["gz", "sim", "-s", "-r", "--headless-rendering", "-v", "2", str(world)]
    # Sensors8 disables rendering without HasConnections(), even when saving is
    # enabled. Camera-info messages activate it without streaming image payloads.
    subscriber_command = ["gz", "topic", "-e", "-t", "/training_segmentation/camera_info"]
    started = time.monotonic()
    subscriber = None
    with (
        (world.parent / "renderer.log").open("x") as log,
        (world.parent / "subscriber.log").open("x") as subscriber_log,
    ):
        process = subprocess.Popen(
            command,
            cwd=world.parent,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            subscriber = subprocess.Popen(
                subscriber_command,
                cwd=world.parent,
                env=env,
                stdout=subscriber_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while len(_pairs(world.parent)) < 2:
                if process.poll() is not None:
                    raise CaptureError(
                        f"renderer exited {process.returncode} before paired captures"
                    )
                if subscriber.poll() is not None:
                    raise CaptureError(f"sensor subscriber exited {subscriber.returncode}")
                if time.monotonic() - started >= timeout_s:
                    raise CaptureError(f"renderer timed out after {timeout_s} seconds")
                time.sleep(0.1)
        finally:
            try:
                _stop_renderer(process)
            finally:
                if subscriber is not None:
                    _stop_renderer(subscriber)
    return {
        "command": command,
        "returncode": process.returncode,
        "subscriber_command": subscriber_command,
        "subscriber_returncode": subscriber.returncode,
        "wall_s": time.monotonic() - started,
    }


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".pending.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def capture_dataset(
    out: Path,
    count: int,
    first_seed: int = 1000,
    max_attempts: int = 256,
    wall_timeout_s: float = 60,
) -> dict:
    """Capture exact requested membership; never hide rejects or finalize an incomplete set."""
    if (
        type(count) is not int
        or count < 1
        or type(max_attempts) is not int
        or max_attempts < count
        or type(first_seed) is not int
        or first_seed < 1000
        or type(wall_timeout_s) not in (int, float)
        or not np.isfinite(wall_timeout_s)
        or wall_timeout_s <= 0
    ):
        raise ValueError(
            "positive count/timeout, max_attempts >= count, training seeds >=1000 required"
        )
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"refusing to overwrite or merge an existing domain: {out}")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generator": "uav_sim.capture_dataset",
        "generator_version": 1,
        "domain": "gazebo_ground_truth",
        "class_names": list(CLASS_NAMES),
        "requested_count": count,
        "first_seed": first_seed,
        "max_attempts": max_attempts,
        "wall_timeout_s": wall_timeout_s,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("capture_dataset.py", "dataset.py", "dataset_world.py", "world.py")
        },
        "samples": [],
        "attempts": [],
    }
    _write_json(out / "capture-plan.json", manifest)
    for seed in range(first_seed, first_seed + max_attempts):
        scene = out / "attempts" / f"scene-{seed:05d}"
        attempt = {"seed": seed, "directory": str(scene.relative_to(out)), "status": "running"}
        manifest["attempts"].append(attempt)
        _write_json(out / "capture-attempts.json", manifest)
        try:
            world = write_capture_world(seed, scene)
            attempt["renderer"] = render_scene(world, wall_timeout_s)
            pairs = _pairs(scene)
            if not pairs:
                raise CaptureError("no exact native image/map counter pair")
            image, labels = pairs[-1]
            if not label_text(cv2.imread(str(labels), cv2.IMREAD_UNCHANGED)):
                raise CaptureError("no visible labelled instance; renderer may not be ready")
            row = export_sample(image, labels, out, f"gazebo_{seed:05d}")
            row.update(seed=seed, native_directory=str(scene.relative_to(out)))
            manifest["samples"].append(row)
            attempt["status"] = "accepted"
        except (CaptureError, OSError, ValueError) as exc:
            attempt.update(status="rejected", error=f"{type(exc).__name__}: {exc}")
        _write_json(out / "capture-attempts.json", manifest)
        if len(manifest["samples"]) == count:
            manifest["count"] = count
            _write_json(out / "manifest.json", manifest)
            return manifest
    raise CaptureError(
        f"only {len(manifest['samples'])}/{count} samples after {max_attempts} attempts"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--max-attempts", type=int, default=256)
    parser.add_argument("--wall-timeout-s", type=float, default=60)
    args = parser.parse_args()
    if shutil.which("gz") is None:
        parser.error("Gazebo CLI required; run inside the reviewed simulation image")
    result = capture_dataset(
        args.out, args.count, args.first_seed, args.max_attempts, args.wall_timeout_s
    )
    print(json.dumps({"count": result["count"], "attempts": len(result["attempts"])}))


if __name__ == "__main__":
    main()
