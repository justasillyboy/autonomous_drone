"""Top-down replay of a recorded match: field, path, releases and referee events. No ROS.

    python3 -m uav_sim.replay results/<run>/ --out results/<run>/replay

Writes map.png (the whole match), map.mp4 (the path growing over match time, sped up) and
alignment.json. Gazebo runs headless in the container, so this is the overview a GUI would
give, drawn from what the run recorded: fc-pose.csv (world-frame model pose), servo.csv
(drop channel) and the referee's <round>-<seed>.json.

Referee events are in match seconds; pose and servo are in sim seconds. The match start is
recovered with the referee's own takeoff rule (the first pose at or above the penalty
floor happened at the takeoff event's t_s), not guessed. alignment.json then checks the
result against the layout: every hit should follow a release by a short fall, released
near the target that was hit. A large distance means the layout is not the one flown
(pass --random-layout for randomised runs).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from uav_core.config import RulebookConfig
from uav_core.types import Round

from uav_sim.balls import DropTrigger
from uav_sim.field import COLOR_HEX, FIELD_LENGTH_M, FIELD_WIDTH_M, Layout
from uav_sim.scenario import make_scenario

BACKGROUND = (38, 38, 38)
FLOOR = (70, 70, 70)
LINE = (200, 200, 200)
# Path coloured by match time (turbo: blue at the start, red at the end): altitude barely
# changes in cruise, while the order of the search is what the overview is for.
TURBO = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
HIT, MISS = (90, 220, 90), (60, 60, 230)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class Run:
    pose: np.ndarray  # (N, 4): sim s, x, y, z in the world frame
    releases: tuple[float, ...]  # sim s of each drop-servo release
    result: dict


def _read_csv(path: Path) -> np.ndarray:
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.size == 0:
        raise ValueError(f"{path} has no rows")
    return data


def load_run(run_dir: Path, result_path: Path | None = None) -> Run:
    run_dir = Path(run_dir)
    if result_path is None:
        candidates = sorted(run_dir.glob("*-[0-9][0-9][0-9][0-9][0-9].json"))
        if len(candidates) != 1:
            raise FileNotFoundError(f"expected exactly one referee result in {run_dir}")
        result_path = candidates[0]
    pose = _read_csv(run_dir / "fc-pose.csv")[:, :4]
    trigger = DropTrigger()
    releases = tuple(
        float(t) for t, pwm in _read_csv(run_dir / "servo.csv")[:, :2] if trigger.update(int(pwm))
    )
    return Run(
        pose[np.argsort(pose[:, 0], kind="stable")], releases, json.loads(result_path.read_text())
    )


def events(run: Run, kind: str) -> list[dict]:
    return [e for e in run.result.get("events", []) if e.get("kind") == kind]


def match_start(run: Run, floor_m: float) -> float:
    """Sim time of the match start: the referee scored takeoff at the first pose >= floor."""
    takeoff = events(run, "takeoff")
    if not takeoff:
        raise ValueError("the referee result has no takeoff event to anchor the timeline")
    above = np.flatnonzero(run.pose[:, 3] >= floor_m)
    if above.size == 0:
        raise ValueError(f"no recorded pose reaches the {floor_m} m takeoff floor")
    return float(run.pose[above[0], 0]) - float(takeoff[0]["t_s"])


def pose_at(run: Run, t_sim: float) -> tuple[float, float, float]:
    t = run.pose[:, 0]
    return tuple(float(np.interp(t_sim, t, run.pose[:, k])) for k in (1, 2, 3))


def alignment(run: Run, layout: Layout, start_s: float) -> list[dict]:
    """Each ball_hit paired with the last release before it, and how far from the hit
    target's centre that release happened."""
    out = []
    for hit in events(run, "ball_hit"):
        t_hit = start_s + float(hit["t_s"])
        before = [r for r in run.releases if r <= t_hit]
        entry = {"target": hit["detail"], "hit_match_s": float(hit["t_s"])}
        if not before:
            out.append(
                entry | {"release_match_s": None, "fall_s": None, "release_to_target_m": None}
            )
            continue
        x, y, _ = pose_at(run, before[-1])
        target = layout.target(hit["detail"])
        entry |= {
            "release_match_s": round(before[-1] - start_s, 3),
            "fall_s": round(t_hit - before[-1], 3),
            "release_to_target_m": round(math.hypot(x - target.x, y - target.y), 3),
        }
        out.append(entry)
    return out


@dataclass(frozen=True)
class MapView:
    px_per_m: int = 40
    margin_px: int = 30
    panel_px: int = 90

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) in pixels: the field plus margins, then the text panel."""
        return (
            round(FIELD_LENGTH_M * self.px_per_m) + 2 * self.margin_px,
            round(FIELD_WIDTH_M * self.px_per_m) + 2 * self.margin_px + self.panel_px,
        )

    def to_px(self, x: float, y: float) -> tuple[int, int]:
        """World metres (y up) -> image pixels (y down), field origin at bottom-left."""
        bottom = self.margin_px + round(FIELD_WIDTH_M * self.px_per_m)
        return self.margin_px + round(x * self.px_per_m), bottom - round(y * self.px_per_m)


def _bgr(hex_colour: str) -> tuple[int, int, int]:
    return tuple(int(hex_colour[i : i + 2], 16) for i in (5, 3, 1))


def _path_colour(fraction: float) -> tuple[int, int, int]:
    return tuple(int(c) for c in TURBO[round(min(max(fraction, 0.0), 1.0) * 255)])


def _draw_field(img: np.ndarray, view: MapView, layout: Layout, hit: set[str]) -> None:
    cv2.rectangle(img, view.to_px(0, FIELD_WIDTH_M), view.to_px(FIELD_LENGTH_M, 0), FLOOR, -1)
    cv2.rectangle(img, view.to_px(0, FIELD_WIDTH_M), view.to_px(FIELD_LENGTH_M, 0), LINE, 1)
    half = layout.helipad_size_m / 2
    hx, hy = layout.helipad_x, layout.helipad_y
    cv2.rectangle(img, view.to_px(hx - half, hy + half), view.to_px(hx + half, hy - half), LINE, 2)
    cv2.putText(img, "H", view.to_px(hx - 0.25, hy - 0.25), FONT, 0.6, LINE, 2, cv2.LINE_AA)
    for gate in layout.gates:
        cv2.circle(
            img, view.to_px(gate.x, gate.y), round(0.8 * view.px_per_m), LINE, 1, cv2.LINE_AA
        )
        cv2.putText(img, gate.label, view.to_px(gate.x - 0.4, gate.y + 1.0), FONT, 0.4, LINE, 1)
    for t in layout.targets:
        centre, r = view.to_px(t.x, t.y), max(round(t.diameter_m / 2 * view.px_per_m), 3)
        cv2.circle(img, centre, r, _bgr(COLOR_HEX[t.color]), -1, cv2.LINE_AA)
        cv2.circle(img, centre, r + 2, HIT if t.label in hit else LINE, 2, cv2.LINE_AA)
        cv2.putText(
            img, t.label, view.to_px(t.x + t.diameter_m / 2 + 0.1, t.y), FONT, 0.45, LINE, 1
        )


def render_map(
    view: MapView, layout: Layout, run: Run, start_s: float, until_s: float | None = None
) -> np.ndarray:
    """The field with the path, releases and score up to match time `until_s` (all if None)."""
    w, h = view.size
    img = np.full((h, w, 3), BACKGROUND, np.uint8)
    end_sim = run.pose[-1, 0] if until_s is None else start_s + until_s
    hits = [e for e in events(run, "ball_hit") if until_s is None or e["t_s"] <= until_s]
    _draw_field(img, view, layout, {e["detail"] for e in hits})
    shown = run.pose[run.pose[:, 0] <= end_sim]
    pts = [view.to_px(x, y) for _, x, y, _ in shown]
    t0, span = run.pose[0, 0], max(run.pose[-1, 0] - run.pose[0, 0], 1e-9)
    for (a, b), t in zip(itertools.pairwise(pts), shown[1:, 0], strict=True):
        cv2.line(img, a, b, _path_colour((t - t0) / span), 2, cv2.LINE_AA)
    for r in run.releases:
        if r <= end_sim:
            x, y, _ = pose_at(run, r)
            cx, cy = view.to_px(x, y)
            cv2.drawMarker(img, (cx, cy), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
    if pts:
        cv2.circle(img, pts[-1], 7, (255, 255, 255), -1, cv2.LINE_AA)
    _draw_panel(img, view, run, start_s, until_s)
    return img


def _draw_panel(img: np.ndarray, view: MapView, run: Run, start_s: float, until_s: float | None):
    top = view.size[1] - view.panel_px + 10
    t_now = until_s if until_s is not None else float(run.result.get("elapsed_s", 0.0))
    shown = [e for e in run.result.get("events", []) if until_s is None or e["t_s"] <= until_s]
    score = sum(int(e.get("points", 0)) for e in shown)
    res = run.result
    title = f"{res.get('scenario', '?')}  t={t_now:6.1f} s  score {score}"
    if until_s is None:
        title += f"/{res.get('score', '?')} (referee)  landed={res.get('landed_on_helipad')}"
    cv2.putText(img, title, (view.margin_px, top + 14), FONT, 0.55, LINE, 1, cv2.LINE_AA)
    log = "  ".join(
        f"{e['t_s']:.0f}s {e['kind']} {e.get('detail', '')}".strip() for e in shown[-6:]
    )
    cv2.putText(img, log, (view.margin_px, top + 40), FONT, 0.42, LINE, 1, cv2.LINE_AA)
    legend = "path colour = time (blue start, red end)   x = ball release   green ring = hit"
    cv2.putText(img, legend, (view.margin_px, top + 64), FONT, 0.4, (160, 160, 160), 1, cv2.LINE_AA)


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """H.264 where OpenCV has it (QuickTime cannot play mp4v), else mp4v."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    raise RuntimeError(f"cannot open a video writer for {path}")


def render_video(
    path: Path, view: MapView, layout: Layout, run: Run, start_s: float, fps: float, speed: float
) -> int:
    """Match time sped up `speed` times at `fps`; returns the number of frames written."""
    end = float(run.pose[-1, 0]) - start_s
    writer = open_writer(path, fps, view.size)
    count = 0
    for t in np.arange(0.0, end + speed / fps, speed / fps):
        writer.write(render_map(view, layout, run, start_s, until_s=min(float(t), end)))
        count += 1
    writer.release()
    return count


def layout_for(result: dict, random_layout: bool) -> Layout:
    """The layout that make_scenario gives the run's seed (in its 'scenario' name)."""
    round_name, seed = result["scenario"].rsplit("-", 1)
    return make_scenario(int(seed), Round(round_name), fixed_layout=not random_layout).layout


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="uav_sim.replay", description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--result", type=Path, help="referee JSON (default: the one in run_dir)")
    parser.add_argument("--out", type=Path, help="output folder (default: run_dir/replay)")
    parser.add_argument("--random-layout", action="store_true", help="run used random_layout:=true")
    parser.add_argument("--px-per-m", type=int, default=40)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--speed", type=float, default=4.0, help="match seconds per video second")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    run = load_run(args.run_dir, args.result)
    layout = layout_for(run.result, args.random_layout)
    start = match_start(run, RulebookConfig().alt_penalty_floor_m)
    view = MapView(px_per_m=args.px_per_m)
    out = args.out or args.run_dir / "replay"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "map.png"), render_map(view, layout, run, start))
    hits = alignment(run, layout, start)
    distances = [h["release_to_target_m"] for h in hits if h["release_to_target_m"] is not None]
    summary = {
        "scenario": run.result.get("scenario"),
        "match_start_sim_s": round(start, 3),
        "releases": len(run.releases),
        "hits": hits,
        "max_release_to_target_m": max(distances) if distances else None,
        "random_layout": args.random_layout,
    }
    if not args.no_video:
        summary["video_frames"] = render_video(
            out / "map.mp4", view, layout, run, start, args.fps, args.speed
        )
    (out / "alignment.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
