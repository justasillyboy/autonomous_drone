"""RemoteBackend: the Backend interface, answered by uav-edge-serve on another host.

load_backend("tcp://10.0.0.2:5600") returns one, so perception_node and uav-edge-bench use a
remote device unchanged; `?encoding=jpeg&quality=90` in the URL picks the frame codec.

PNG is the default because it is lossless: detections match local inference exactly. JPEG
is smaller but re-encoding moves borderline instances across the confidence threshold
(measured in docs/experiments/hil/2026-10-31-remote-inference-loopback.json).

`last_timing` splits each request into encode, network and the server's stages: transport
is a cost the real drone (camera on the Pi) does not pay, and it is reported apart from
perception latency.
"""

from __future__ import annotations

import socket
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np
from uav_core.perception import RawInstance

from uav_edge.remote import protocol

DEFAULT_PORT = 5600
DEFAULT_ENCODING = "png"
DEFAULT_JPEG_QUALITY = 90
_URL_OPTIONS = ("encoding", "quality")


class RemoteError(RuntimeError):
    """The remote inference failed or the link to the server broke."""


def parse_url(url: str) -> tuple[str, int]:
    parts = urlsplit(url)
    if parts.scheme != "tcp" or not parts.hostname:
        raise ValueError(f"expected tcp://host[:port], not {url!r}")
    port = parts.port if parts.port is not None else DEFAULT_PORT
    if not 0 < port < 65536:
        raise ValueError(f"bad port in {url!r}")
    return parts.hostname, port


def url_options(url: str) -> dict[str, str]:
    """The codec options in a tcp:// URL's query string; unknown keys are an error."""
    query = parse_qs(urlsplit(url).query, strict_parsing=False)
    unknown = sorted(set(query) - set(_URL_OPTIONS))
    if unknown:
        raise ValueError(f"unknown options {unknown} in {url!r} (known: {_URL_OPTIONS})")
    return {key: values[-1] for key, values in query.items()}


class RemoteBackend:
    def __init__(
        self,
        url: str,
        *,
        encoding: str | None = None,
        jpeg_quality: int | None = None,
        timeout_s: float = 2.0,
    ):
        """Explicit arguments win over the URL's options, which win over the defaults."""
        options = url_options(url)
        encoding = encoding or options.get("encoding", DEFAULT_ENCODING)
        if jpeg_quality is None:
            jpeg_quality = int(options.get("quality", DEFAULT_JPEG_QUALITY))
        if not 1 <= jpeg_quality <= 100:
            raise ValueError(f"JPEG quality must be 1-100, not {jpeg_quality}")
        if encoding not in protocol.ENCODINGS:
            raise ValueError(f"encoding must be one of {protocol.ENCODINGS}, not {encoding!r}")
        self.address = parse_url(url)
        self.encoding, self.jpeg_quality, self.timeout_s = encoding, jpeg_quality, timeout_s
        self.last_timing: dict[str, float] = {}
        self._sock: socket.socket | None = None
        self._stream = None
        self._seq = 0

    def _connect(self):
        if self._stream is None:
            try:
                sock = socket.create_connection(self.address, timeout=self.timeout_s)
            except OSError as exc:
                raise RemoteError(
                    f"cannot reach {self.address[0]}:{self.address[1]}: {exc}"
                ) from exc
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock, self._stream = sock, sock.makefile("rwb")
        return self._stream

    def infer(self, frame_bgr: np.ndarray) -> list[RawInstance]:
        t0 = time.perf_counter()
        fields, payload = protocol.encode_frame(frame_bgr, self.encoding, self.jpeg_quality)
        self._seq += 1
        header = {"v": protocol.VERSION, "seq": self._seq, **fields}
        t1 = time.perf_counter()
        try:
            stream = self._connect()
            protocol.write_message(stream, header, payload)
            message = protocol.read_message(stream)
            if message is None:
                raise protocol.ProtocolError("server closed the connection")
        except (OSError, protocol.ProtocolError) as exc:
            self.close()  # the next call reconnects
            raise RemoteError(f"link to {self.address[0]}:{self.address[1]} failed: {exc}") from exc
        t2 = time.perf_counter()
        response, masks = message
        if response.get("seq") != self._seq:
            self.close()
            raise RemoteError(f"sequence mismatch: sent {self._seq}, got {response.get('seq')}")
        if not response.get("ok"):
            raise RemoteError(f"remote inference failed: {response.get('error')}")
        try:
            instances = protocol.unpack_instances(response["instances"], masks)
        except (KeyError, protocol.ProtocolError) as exc:
            raise RemoteError(f"malformed response: {exc}") from exc
        t3 = time.perf_counter()
        self.last_timing = self._timing(response["server_ms"], t0, t1, t2, t3, len(payload))
        return instances

    @staticmethod
    def _timing(server: dict, t0: float, t1: float, t2: float, t3: float, size: int) -> dict:
        round_trip = (t2 - t1) * 1000.0
        stages = {f"server_{k}": float(server[k]) for k in protocol.SERVER_STAGES}
        return {
            "encode": (t1 - t0) * 1000.0,
            "round_trip": round_trip,
            **stages,
            "server_total": float(server["total"]),
            "network": max(round_trip - float(server["total"]), 0.0),
            "unpack": (t3 - t2) * 1000.0,
            "request_bytes": float(size),
        }

    def close(self) -> None:
        for res in (self._stream, self._sock):
            if res is not None:
                res.close()
        self._sock = self._stream = None
