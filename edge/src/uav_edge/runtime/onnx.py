"""ONNX Runtime backend: runs an Ultralytics YOLO-seg export (no built-in NMS) on the CPU.

Used on the Mac for offline videos and as the Pi 5 CPU baseline against the Hailo accelerator.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from uav_core.perception import RawInstance

from uav_edge.runtime.base import class_map
from uav_edge.runtime.letterbox import Letterbox
from uav_edge.runtime.yolo_seg import decode


def to_blob(img_bgr: np.ndarray) -> np.ndarray:
    """uint8 BGR HWC -> float32 RGB NCHW in [0, 1]."""
    rgb = img_bgr[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(rgb, dtype=np.float32)[None] / 255.0


class OnnxBackend:
    def __init__(
        self,
        model_path: str | Path,
        conf: float = 0.5,
        iou: float = 0.7,
        providers: list[str] | None = None,
        threads: int | None = None,
        allow_spinning: bool | None = None,
    ):
        if threads is not None and (type(threads) is not int or threads < 0):
            raise ValueError("ONNX threads must be a nonnegative integer")
        options = None
        if threads is not None or allow_spinning is not None:
            options = ort.SessionOptions()
            if threads is not None:
                options.intra_op_num_threads = threads
            if allow_spinning is not None:
                for kind in ("intra_op", "inter_op"):
                    options.add_session_config_entry(
                        f"session.{kind}.allow_spinning", str(int(allow_spinning))
                    )
        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=providers or ["CPUExecutionProvider"]
        )
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self.in_h, self.in_w = int(inp.shape[2]), int(inp.shape[3])
        meta = self._session.get_modelmeta().custom_metadata_map
        if "names" not in meta:
            raise ValueError(f"{model_path}: no 'names' metadata; export it with Ultralytics")
        self.classes = class_map(meta["names"])
        self.conf = conf
        self.iou = iou

    def infer(self, frame_bgr: np.ndarray) -> list[RawInstance]:
        lb, blob = self.preprocess(frame_bgr)
        return self.postprocess(self.run(blob), lb)

    # The three stages, separately timed by uav-edge-bench.
    def preprocess(self, frame_bgr: np.ndarray) -> tuple[Letterbox, np.ndarray]:
        h, w = frame_bgr.shape[:2]
        lb = Letterbox(w, h, self.in_w, self.in_h)
        return lb, to_blob(lb.apply(frame_bgr))

    def run(self, blob: np.ndarray) -> list[np.ndarray]:
        return self._session.run(None, {self._input_name: blob})

    def postprocess(self, outputs: list[np.ndarray], lb: Letterbox) -> list[RawInstance]:
        pred, proto = outputs
        return decode(pred, proto, lb, self.classes, self.conf, self.iou)
