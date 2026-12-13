"""Remote (uav-edge-serve) versus local detections on the same video frames, per codec.

    uv run uav-edge-serve --weights MODEL --host 127.0.0.1 --port 5611 &
    uv run python docs/experiments/hil/remote_equivalence.py VIDEO MODEL tcp://127.0.0.1:5611 60

A frame is identical when `detect` returns equal lists. For frames with the same number of
detections, centre/radius deltas pair detections by position; a frame whose count differs
is only counted, since its pairing is undefined.
"""

from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from uav_core.config import PerceptionConfig
from uav_core.perception import detect
from uav_edge.remote.client import RemoteBackend
from uav_edge.runtime import load_backend

CODECS = (("raw", 90), ("png", 90), ("jpeg", 90), ("jpeg", 95))


def read_frames(video: str, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video)
    frames = []
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    return frames


def compare(local, remote, frames, cfg) -> dict:
    identical = count_differs = label_differs = detections = 0
    centre, radius = [], []
    for frame in frames:
        a, b = detect(local.infer(frame), frame, cfg), detect(remote.infer(frame), frame, cfg)
        detections += len(a)
        identical += a == b
        if len(a) != len(b):
            count_differs += 1
            continue
        key = lambda d: (d.cx, d.cy)  # noqa: E731
        for x, y in zip(sorted(a, key=key), sorted(b, key=key), strict=True):
            label_differs += (x.cls, x.color) != (y.cls, y.color)
            centre.append(float(np.hypot(x.cx - y.cx, x.cy - y.cy)))
            radius.append(float(abs(x.radius - y.radius)))
    return {
        "identical_frames": identical,
        "frames_detection_count_differs": count_differs,
        "paired_class_or_colour_differs": label_differs,
        "local_detections": detections,
        "paired_centre_px_p50": float(np.median(centre)) if centre else 0.0,
        "paired_radius_px_p50": float(np.median(radius)) if radius else 0.0,
    }


def main(video: str, weights: str, url: str, n: int) -> None:
    local, cfg, frames = load_backend(weights), PerceptionConfig(), read_frames(video, n)
    report = {"frames": len(frames), "frame_shape": list(frames[0].shape)}
    for encoding, quality in CODECS:
        remote = RemoteBackend(url, encoding=encoding, jpeg_quality=quality)
        name = encoding if encoding != "jpeg" else f"jpeg_q{quality}"
        report[name] = compare(local, remote, frames, cfg)
        remote.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
