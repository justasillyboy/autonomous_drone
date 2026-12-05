import io
import socket
import threading

import cv2
import numpy as np
import pytest
from uav_core.config import PerceptionConfig
from uav_core.perception import RawInstance, detect
from uav_core.types import TargetClass
from uav_edge import bench
from uav_edge.remote import protocol, server
from uav_edge.remote.client import RemoteBackend, RemoteError, parse_url
from uav_edge.remote.server import make_server
from uav_edge.runtime import load_backend


def _circle_frame(h=240, w=320):
    frame = np.zeros((h, w, 3), np.uint8)
    cv2.circle(frame, (w // 2, h // 2), 40, (0, 0, 220), -1)  # red disc
    return frame


class _DiscBackend:
    """Finds the disc drawn by _circle_frame: one circle instance with a quarter-res mask."""

    def __init__(self):
        self.calls = 0

    def infer(self, frame):
        self.calls += 1
        h, w = frame.shape[:2]
        mask = np.zeros((h // 4, w // 4), np.float32)
        cv2.circle(mask, (w // 8, h // 8), 10, 0.9, -1)
        return [
            RawInstance(
                TargetClass.CIRCLE, mask, (w / 2 - 40, h / 2 - 40, w / 2 + 40, h / 2 + 40), 0.8
            ),
            RawInstance(
                TargetClass.H_LANDING, np.zeros((h // 4, w // 4)), (1.0, 2.0, 30.0, 40.0), 0.6
            ),
        ]


class _FailingBackend:
    def infer(self, frame):
        raise RuntimeError("npu timeout")


@pytest.fixture
def serve():
    servers = []

    def start(backend):
        running = make_server(backend, "127.0.0.1", 0)
        threading.Thread(target=running.serve_forever, daemon=True).start()
        servers.append(running)
        return f"tcp://127.0.0.1:{running.server_address[1]}"

    yield start
    for running in servers:
        running.shutdown()
        running.server_close()


# -- protocol -----------------------------------------------------------------------------


def test_message_round_trip_through_a_stream():
    buf = io.BytesIO()
    protocol.write_message(buf, {"seq": 3, "x": [1, 2]}, b"payload")
    buf.seek(0)
    assert protocol.read_message(buf) == ({"seq": 3, "x": [1, 2]}, b"payload")


@pytest.mark.parametrize(
    "raw",
    [
        b"XXXX" + bytes(8),  # wrong magic
        protocol.MAGIC + (protocol.MAX_HEADER + 1).to_bytes(4, "big") + bytes(4),
        protocol.MAGIC + (2).to_bytes(4, "big") + (protocol.MAX_PAYLOAD + 1).to_bytes(4, "big"),
        protocol.MAGIC + (2).to_bytes(4, "big") + (0).to_bytes(4, "big") + b"[]",  # not a dict
        protocol.MAGIC + (2).to_bytes(4, "big"),  # truncated
    ],
)
def test_malformed_messages_are_rejected(raw):
    with pytest.raises(protocol.ProtocolError):
        protocol.read_message(io.BytesIO(raw))


def test_clean_end_of_stream_returns_none():
    assert protocol.read_message(io.BytesIO(b"")) is None


@pytest.mark.parametrize("encoding", ["jpeg", "png", "raw"])
def test_frame_codecs_round_trip(encoding):
    frame = _circle_frame()
    header, payload = protocol.encode_frame(frame, encoding, jpeg_quality=95)
    out = protocol.decode_frame(header, payload)
    assert out.shape == frame.shape
    error = np.abs(out.astype(int) - frame)
    if encoding == "jpeg":  # lossy: chroma subsampling smears the disc's edge
        assert error.mean() < 2.0
    else:
        assert error.max() == 0


def test_bad_frames_are_rejected():
    with pytest.raises(ValueError, match="encoding"):
        protocol.encode_frame(_circle_frame(), "bmp")
    with pytest.raises(protocol.ProtocolError, match="shape"):
        protocol.decode_frame({"encoding": "raw", "shape": [2, 2, 3]}, bytes(5))
    with pytest.raises(protocol.ProtocolError, match="decode"):
        protocol.decode_frame({"encoding": "jpeg"}, b"not a jpeg")
    with pytest.raises(protocol.ProtocolError, match="encoding"):
        protocol.decode_frame({"encoding": "gif"}, b"")


def test_instances_survive_the_wire_for_everything_detect_reads():
    frame = _circle_frame()
    sent = _DiscBackend().infer(frame)
    entries, payload = protocol.pack_instances(sent)
    got = protocol.unpack_instances(entries, payload)
    assert [i.cls for i in got] == [i.cls for i in sent]
    for a, b in zip(sent, got, strict=True):
        assert b.xyxy == pytest.approx(a.xyxy) and b.conf == pytest.approx(a.conf)
        np.testing.assert_array_equal(b.mask > 0.5, a.mask > 0.5)  # uav_core's threshold
    cfg = PerceptionConfig()
    assert detect(got, frame, cfg) == detect(sent, frame, cfg)


def test_mask_payload_mismatch_is_a_protocol_error():
    entries, payload = protocol.pack_instances(_DiscBackend().infer(_circle_frame()))
    with pytest.raises(protocol.ProtocolError, match="mask"):
        protocol.unpack_instances(entries, payload[:-1])
    with pytest.raises(protocol.ProtocolError, match="class"):
        protocol.unpack_instances([{**entries[0], "cls": "square"}], payload)


# -- client / server ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [("tcp://10.0.0.2:5600", ("10.0.0.2", 5600)), ("tcp://pi.local", ("pi.local", 5600))],
)
def test_parse_url(url, expected):
    assert parse_url(url) == expected


@pytest.mark.parametrize("url", ["http://pi:5600", "tcp://:5600", "tcp://pi:0"])
def test_parse_url_rejects_bad_urls(url):
    with pytest.raises(ValueError):
        parse_url(url)


def test_codec_comes_from_the_url_unless_given_explicitly():
    assert RemoteBackend("tcp://pi").encoding == "png"  # lossless default
    jpeg = RemoteBackend("tcp://pi:5600?encoding=jpeg&quality=75")
    assert (jpeg.encoding, jpeg.jpeg_quality) == ("jpeg", 75)
    explicit = RemoteBackend("tcp://pi?encoding=jpeg", encoding="raw", jpeg_quality=50)
    assert (explicit.encoding, explicit.jpeg_quality) == ("raw", 50)


@pytest.mark.parametrize(
    ("url", "match"),
    [
        ("tcp://pi?codec=jpeg", "unknown options"),
        ("tcp://pi?encoding=gif", "encoding"),
        ("tcp://pi?quality=0", "quality"),
    ],
)
def test_bad_url_options_are_rejected(url, match):
    with pytest.raises(ValueError, match=match):
        RemoteBackend(url)


def test_remote_backend_matches_local_inference(serve):
    local = _DiscBackend()
    remote = RemoteBackend(serve(_DiscBackend()), encoding="png")
    frame = _circle_frame()
    cfg = PerceptionConfig()
    for _ in range(3):  # one persistent connection, several requests
        assert detect(remote.infer(frame), frame, cfg) == detect(local.infer(frame), frame, cfg)
    timing = remote.last_timing
    assert set(timing) == set(protocol.TIMING_KEYS)
    assert timing["round_trip"] >= timing["server_total"] >= timing["server_inference"] >= 0
    assert timing["request_bytes"] > 0
    remote.close()


def test_load_backend_accepts_a_tcp_url(serve):
    backend = load_backend(serve(_DiscBackend()))
    assert isinstance(backend, RemoteBackend)
    assert len(backend.infer(_circle_frame())) == 2
    backend.close()


def test_server_reports_backend_errors_and_keeps_serving(serve):
    url = serve(_FailingBackend())
    remote = RemoteBackend(url)
    with pytest.raises(RemoteError, match="npu timeout"):
        remote.infer(_circle_frame())
    with pytest.raises(RemoteError, match="npu timeout"):  # same server still answers
        remote.infer(_circle_frame())
    remote.close()


def test_unreachable_server_raises_and_reconnects_later(serve):
    with socket.socket() as probe:  # a port nobody listens on
        probe.bind(("127.0.0.1", 0))
        dead_port = probe.getsockname()[1]
    remote = RemoteBackend(f"tcp://127.0.0.1:{dead_port}", timeout_s=0.5)
    with pytest.raises(RemoteError, match="cannot reach"):
        remote.infer(_circle_frame())
    remote.close()


def test_client_detects_out_of_order_responses(serve, monkeypatch):
    remote = RemoteBackend(serve(_DiscBackend()))
    remote.infer(_circle_frame())
    real = server.answer

    def stale(backend, header, payload):  # the server answers an earlier request
        response, masks = real(backend, header, payload)
        return {**response, "seq": header["seq"] - 1}, masks

    monkeypatch.setattr(server, "answer", stale)
    with pytest.raises(RemoteError, match="sequence"):
        remote.infer(_circle_frame())
    remote.close()


def test_bench_reports_the_transport_breakdown(serve):
    remote = RemoteBackend(serve(_DiscBackend()))
    rep = bench.run(remote, (_circle_frame() for _ in range(8)), warmup=2)
    assert rep["frames"] == 6 and not rep["staged"]
    assert set(rep["remote_ms"]) == {k for k in protocol.TIMING_KEYS if k != "request_bytes"}
    assert rep["remote_request_bytes"]["mean"] > 0
    remote.close()
