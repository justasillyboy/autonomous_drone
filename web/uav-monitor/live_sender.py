#!/usr/bin/env python3
"""Replay a UAV log as a live telemetry stream (Server-Sent Events) for the web monitor.

Stands in for the ground-station bridge during development: it re-stamps every sample with
the current wall-clock time and broadcasts it at the original pace. A real bridge only has to
emit the same JSON messages (see README.md, "Live mode").

    python3 live_sender.py uav-log.json [--port 8766] [--speed 1] [--loop]

Then in the web monitor: "● Trực tiếp" -> http://localhost:8766/stream
Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def load_log(path: Path) -> tuple[dict, list[dict], list[dict]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            rows = [{k: v for k, v in r.items() if v != ""} for r in csv.DictReader(f)]
        return {"name": path.name}, rows, []
    if path.suffix.lower() == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        meta = next((r for r in rows if r.get("type") == "meta"), {"name": path.name})
        events = [r for r in rows if r.get("type") == "event"]
        return meta, [r for r in rows if r.get("type") not in ("meta", "event")], events
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {"name": path.name}, data, []
    return data.get("meta", {}), data["samples"], data.get("events", [])


class Hub:
    """Fan-out of messages to connected clients, with a backfill of what was already sent."""

    def __init__(self, meta: dict) -> None:
        self.meta = {"type": "meta", **{k: v for k, v in meta.items() if k != "type"}}
        self.history: list[dict] = []
        self.clients: list[queue.Queue] = []
        self.lock = threading.Lock()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self.lock:
            q.put(self.meta)
            samples = [m for m in self.history if m.get("type") != "event"]
            events = [m for m in self.history if m.get("type") == "event"]
            if samples:
                q.put(samples)  # one array message = backfill of the flight so far
            for e in events:
                q.put(e)
            self.clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def publish(self, msg: dict) -> None:
        with self.lock:
            self.history.append(msg)
            for q in self.clients:
                q.put(msg)

    def reset(self) -> None:
        with self.lock:
            self.history.clear()


def player(hub: Hub, samples: list[dict], events: list[dict], speed: float, loop: bool) -> None:
    t_key = lambda r: float(r["t"])  # noqa: E731
    samples = sorted(samples, key=t_key)
    events = sorted(events, key=t_key)
    while True:
        hub.reset()
        t0 = float(samples[0]["t"])
        wall0 = time.time()
        ei = 0
        for s in samples:
            due = wall0 + (float(s["t"]) - t0) / speed
            time.sleep(max(0.0, due - time.time()))
            now = time.time()
            while ei < len(events) and float(events[ei]["t"]) <= float(s["t"]):
                ev = events[ei]
                kind = ev.get("kind") or (ev.get("type") if ev.get("type") != "event" else None)
                hub.publish({**ev, "type": "event", "kind": kind, "t": now})
                ei += 1
            hub.publish({**s, "t": now})
        if not loop:
            return
        time.sleep(3)


def make_handler(hub: Hub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the console quiet
            pass

        def do_GET(self):
            if self.path.split("?")[0] != "/stream":
                self.send_error(404, "use /stream")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            q = hub.subscribe()
            print(f"client connected: {self.client_address[0]}")
            try:
                while True:
                    try:
                        msg = q.get(timeout=10)
                        self.wfile.write(
                            f"data: {json.dumps(msg, ensure_ascii=False)}\n\n".encode()
                        )
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                hub.unsubscribe(q)
                print(f"client left: {self.client_address[0]}")

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "log", type=Path, help="log file (.json, .jsonl or .csv) in the monitor's schema"
    )
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument(
        "--speed", type=float, default=1.0, help="playback speed factor (default 1 = real time)"
    )
    ap.add_argument("--loop", action="store_true", help="restart the flight when it ends")
    a = ap.parse_args()
    meta, samples, events = load_log(a.log)
    if len(samples) < 2:
        raise SystemExit("log needs at least 2 samples")
    hub = Hub(meta)
    threading.Thread(
        target=player, args=(hub, samples, events, a.speed, a.loop), daemon=True
    ).start()
    print(
        f"{len(samples)} samples, {len(events)} events -> "
        f"http://localhost:{a.port}/stream (Ctrl+C to stop)"
    )
    ThreadingHTTPServer(("", a.port), make_handler(hub)).serve_forever()


if __name__ == "__main__":
    main()
