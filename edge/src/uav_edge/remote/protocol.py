"""Wire format between RemoteBackend (client) and uav-edge-serve (server). Stdlib + numpy +
OpenCV only, so the server runs in whichever Python the device runtime is built for.

A message is MAGIC, two big-endian uint32 (header length, payload length), a UTF-8 JSON
object and an opaque payload:

- request: {"v", "seq", "encoding": "jpeg"|"png"|"raw", "shape"} + the encoded frame
- response: {"v", "seq", "ok", "instances" | "error", "server_ms"} + the packed masks

Masks travel as bits of `mask > 0.5`, the threshold uav_core.perception.geometry applies,
so everything `detect` reads is unchanged by the trip.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from typing import Any, BinaryIO

import cv2
import numpy as np
from uav_core.perception import RawInstance
from uav_core.types import TargetClass

VERSION = 1
MAGIC = b"UAVR"
MAX_HEADER = 1 << 16
MAX_PAYLOAD = 32 << 20
MASK_THRESHOLD = 0.5
ENCODINGS = ("jpeg", "png", "raw")
SERVER_STAGES = ("decode", "inference", "pack")
# One request as RemoteBackend measures it: ms, except request_bytes.
TIMING_KEYS = (
    "encode",
    "round_trip",
    "server_decode",
    "server_inference",
    "server_pack",
    "server_total",
    "network",
    "unpack",
    "request_bytes",
)

_LENGTHS = struct.Struct("!II")


class ProtocolError(Exception):
    """The peer sent something that is not a valid message."""


def write_message(stream: BinaryIO, header: dict[str, Any], payload: bytes = b"") -> None:
    head = json.dumps(header, separators=(",", ":")).encode()
    stream.write(MAGIC + _LENGTHS.pack(len(head), len(payload)) + head + payload)
    stream.flush()


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    data = stream.read(n)
    if data is None or len(data) != n:
        raise ProtocolError(f"stream ended after {0 if data is None else len(data)}/{n} bytes")
    return data


def read_message(stream: BinaryIO) -> tuple[dict[str, Any], bytes] | None:
    """The next message, or None when the peer closed the stream between messages."""
    magic = stream.read(len(MAGIC))
    if not magic:
        return None
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r}")
    head_len, payload_len = _LENGTHS.unpack(_read_exact(stream, _LENGTHS.size))
    if head_len > MAX_HEADER or payload_len > MAX_PAYLOAD:
        raise ProtocolError(f"message too large ({head_len} + {payload_len} bytes)")
    try:
        header = json.loads(_read_exact(stream, head_len))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"header is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ProtocolError("header is not a JSON object")
    return header, _read_exact(stream, payload_len)


def encode_frame(
    frame_bgr: np.ndarray, encoding: str = "jpeg", jpeg_quality: int = 90
) -> tuple[dict[str, Any], bytes]:
    """(request header fields, payload) for one BGR frame."""
    if encoding not in ENCODINGS:
        raise ValueError(f"encoding must be one of {ENCODINGS}, not {encoding!r}")
    fields: dict[str, Any] = {"encoding": encoding, "shape": list(frame_bgr.shape)}
    if encoding == "raw":
        return fields, np.ascontiguousarray(frame_bgr, np.uint8).tobytes()
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if encoding == "jpeg" else []
    ok, buf = cv2.imencode(".jpg" if encoding == "jpeg" else ".png", frame_bgr, params)
    if not ok:
        raise ValueError(f"cannot encode the frame as {encoding}")
    return fields, buf.tobytes()


def decode_frame(header: dict[str, Any], payload: bytes) -> np.ndarray:
    encoding = header.get("encoding")
    if encoding == "raw":
        shape = tuple(int(v) for v in header.get("shape", ()))
        if len(shape) != 3 or shape[2] != 3 or int(np.prod(shape)) != len(payload):
            raise ProtocolError(f"raw frame shape {shape} does not match {len(payload)} bytes")
        return np.frombuffer(payload, np.uint8).reshape(shape)
    if encoding in ("jpeg", "png"):
        img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ProtocolError(f"cannot decode the {encoding} frame")
        return img
    raise ProtocolError(f"unknown frame encoding {encoding!r}")


def pack_instances(instances: Sequence[RawInstance]) -> tuple[list[dict[str, Any]], bytes]:
    entries, chunks = [], []
    for inst in instances:
        bits = np.asarray(inst.mask) > MASK_THRESHOLD
        chunks.append(np.packbits(bits, axis=None).tobytes())
        entries.append(
            {
                "cls": inst.cls.value,
                "xyxy": [float(v) for v in inst.xyxy],
                "conf": float(inst.conf),
                "mask_shape": list(bits.shape),
            }
        )
    return entries, b"".join(chunks)


def unpack_instances(entries: Sequence[dict[str, Any]], payload: bytes) -> list[RawInstance]:
    classes = {c.value: c for c in TargetClass}
    out, offset = [], 0
    for entry in entries:
        if entry.get("cls") not in classes:
            raise ProtocolError(f"unknown class {entry.get('cls')!r}")
        mh, mw = (int(v) for v in entry["mask_shape"])
        size = (mh * mw + 7) // 8
        if offset + size > len(payload):
            raise ProtocolError("mask payload is shorter than the instances need")
        bits = np.unpackbits(np.frombuffer(payload, np.uint8, size, offset), count=mh * mw)
        offset += size
        x1, y1, x2, y2 = (float(v) for v in entry["xyxy"])
        mask = bits.reshape(mh, mw).astype(np.float32)
        out.append(RawInstance(classes[entry["cls"]], mask, (x1, y1, x2, y2), float(entry["conf"])))
    if offset != len(payload):
        raise ProtocolError(f"{len(payload) - offset} unread mask bytes")
    return out
