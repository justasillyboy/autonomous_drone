"""uav-edge-serve: run a backend for RemoteBackend clients over TCP. No ROS.

    uav-edge-serve --weights best.hef --host 0.0.0.0 --port 5600     # on the Pi

The Pi's HailoRT binding exists only for the host's Python, which the ROS container does not
share; serving inference from the host environment keeps the working device stack untouched
while the rest of the flight stack runs wherever ROS does. One client at a time: the device
is a single queue, and frames are answered in order.
"""

from __future__ import annotations

import argparse
import logging
import socket
import socketserver
import time
from collections.abc import Sequence
from pathlib import Path

from uav_edge.remote import protocol
from uav_edge.runtime import Backend, load_backend

log = logging.getLogger("uav-edge-serve")


def _ms(t0: float, t1: float) -> float:
    return round((t1 - t0) * 1000.0, 3)


def answer(backend: Backend, header: dict, payload: bytes) -> tuple[dict, bytes]:
    """The response to one request; backend and decode failures become error responses."""
    seq = header.get("seq")
    t0 = time.perf_counter()
    try:
        if header.get("v") != protocol.VERSION:
            raise protocol.ProtocolError(f"unsupported protocol version {header.get('v')!r}")
        frame = protocol.decode_frame(header, payload)
        t1 = time.perf_counter()
        instances = backend.infer(frame)
        t2 = time.perf_counter()
        entries, masks = protocol.pack_instances(instances)
        t3 = time.perf_counter()
    except Exception as exc:  # reported to the client, which raises RemoteError
        log.warning("request %s failed: %s", seq, exc)
        return {"v": protocol.VERSION, "seq": seq, "ok": False, "error": str(exc)}, b""
    timing = dict(zip(protocol.SERVER_STAGES, (_ms(t0, t1), _ms(t1, t2), _ms(t2, t3)), strict=True))
    response = {
        "v": protocol.VERSION,
        "seq": seq,
        "ok": True,
        "instances": entries,
        "server_ms": timing | {"total": _ms(t0, t3)},
    }
    return response, masks


class _Handler(socketserver.StreamRequestHandler):
    def setup(self) -> None:
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        super().setup()

    def handle(self) -> None:
        log.info("client %s connected", self.client_address)
        try:
            while (message := protocol.read_message(self.rfile)) is not None:
                protocol.write_message(self.wfile, *answer(self.server.backend, *message))
        except (protocol.ProtocolError, ConnectionError) as exc:
            log.warning("dropping client %s: %s", self.client_address, exc)
        log.info("client %s disconnected", self.client_address)


class InferenceServer(socketserver.TCPServer):
    allow_reuse_address = True

    def __init__(self, backend: Backend, address: tuple[str, int]):
        self.backend = backend
        super().__init__(address, _Handler)


def make_server(backend: Backend, host: str, port: int) -> InferenceServer:
    """A bound server; port 0 picks a free one (see server_address)."""
    return InferenceServer(backend, (host, port))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="uav-edge-serve", description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", type=Path, required=True, help=".hef, .onnx or .pt")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5600)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    backend = load_backend(args.weights, args.conf)
    with make_server(backend, args.host, args.port) as server:
        log.info("serving %s on %s:%d", args.weights.name, *server.server_address[:2])
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if hasattr(backend, "close"):
                backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
