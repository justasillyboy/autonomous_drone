import csv
import json

import cv2
import numpy as np
import pytest
from uav_core.config import RulebookConfig
from uav_sim import replay
from uav_sim.field import COLOR_HEX, qualifier_layout

LAYOUT = qualifier_layout()
FLOOR = RulebookConfig().alt_penalty_floor_m
START = 20.0  # sim time the referee started the match


def _write_run(tmp_path, hit_offset_m=0.0, events=None):
    """A drone that climbs on the helipad, flies to F1, releases, and lands back."""
    f1 = LAYOUT.target("F1")
    hx, hy = LAYOUT.helipad_x, LAYOUT.helipad_y
    rows = []
    for k in range(0, 601):
        t = START + k * 0.1
        if t < START + 10:  # climb to 4 m above the helipad
            x, y, z = hx, hy, 0.2 + 0.4 * (t - START)
        elif t < START + 30:  # cruise to F1 (+ offset) and hover
            a = min((t - START - 10) / 10, 1.0)
            x, y, z = hx + a * (f1.x + hit_offset_m - hx), hy, 4.2
        elif t < START + 50:  # back home
            a = min((t - START - 30) / 10, 1.0)
            x, y, z = f1.x + hit_offset_m + a * (hx - f1.x - hit_offset_m), hy, 4.2
        else:
            x, y, z = hx, hy, max(4.2 - 0.6 * (t - START - 50), 0.2)
        rows.append((round(t, 3), x, y, z))
    with (tmp_path / "fc-pose.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stamp_s", "east", "north", "up"])
        w.writerows(rows)
    with (tmp_path / "servo.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stamp_s", "pwm9"])
        w.writerows([(START + 1.0, 1100), (START + 25.0, 1900), (START + 25.5, 1100)])
    takeoff_t = (FLOOR - 0.2) / 0.4  # the first pose at or above the floor
    events = events or [
        {"t_s": round(takeoff_t, 3), "kind": "takeoff", "points": 20, "detail": ""},
        {"t_s": 25.7, "kind": "ball_hit", "points": 20, "detail": "F1"},
        {"t_s": 59.0, "kind": "landing", "points": 30, "detail": ""},
    ]
    result = {
        "scenario": "qualifier-00000",
        "round": "qualifier",
        "score": 70,
        "elapsed_s": 59.0,
        "targets_hit": ["F1"],
        "balls_dropped": 1,
        "landed_on_helipad": True,
        "events": events,
    }
    (tmp_path / "qualifier-00000.json").write_text(json.dumps(result))
    return tmp_path


def test_load_run_reads_pose_releases_and_result(tmp_path):
    run = replay.load_run(_write_run(tmp_path))
    assert run.pose.shape == (601, 4)
    assert run.releases == pytest.approx((START + 25.0,))
    assert run.result["scenario"] == "qualifier-00000"


def test_load_run_requires_exactly_one_result(tmp_path):
    _write_run(tmp_path)
    (tmp_path / "qualifier-00001.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="exactly one"):
        replay.load_run(tmp_path)


def test_match_start_follows_the_referee_takeoff_rule(tmp_path):
    run = replay.load_run(_write_run(tmp_path))
    assert replay.match_start(run, FLOOR) == pytest.approx(START, abs=0.11)


def test_match_start_needs_a_takeoff_event(tmp_path):
    run = replay.load_run(_write_run(tmp_path, events=[{"t_s": 1.0, "kind": "landing"}]))
    with pytest.raises(ValueError, match="takeoff"):
        replay.match_start(run, FLOOR)


def test_alignment_pairs_each_hit_with_its_release(tmp_path):
    run = replay.load_run(_write_run(tmp_path))
    (hit,) = replay.alignment(run, LAYOUT, replay.match_start(run, FLOOR))
    assert hit["target"] == "F1"
    assert hit["fall_s"] == pytest.approx(0.7, abs=0.15)
    assert hit["release_to_target_m"] == pytest.approx(0.0, abs=0.05)


def test_alignment_exposes_a_wrong_layout(tmp_path):
    run = replay.load_run(_write_run(tmp_path, hit_offset_m=3.0))
    (hit,) = replay.alignment(run, LAYOUT, replay.match_start(run, FLOOR))
    assert hit["release_to_target_m"] == pytest.approx(3.0, abs=0.05)


def test_hit_without_an_earlier_release_is_reported(tmp_path):
    events = [
        {"t_s": 6.5, "kind": "takeoff"},
        {"t_s": 2.0, "kind": "ball_hit", "detail": "F1"},  # before any release
    ]
    run = replay.load_run(_write_run(tmp_path, events=events))
    (hit,) = replay.alignment(run, LAYOUT, replay.match_start(run, FLOOR))
    assert hit["release_match_s"] is None and hit["release_to_target_m"] is None


def test_world_to_pixel_puts_the_origin_bottom_left():
    view = replay.MapView(px_per_m=10)
    assert view.size == (240 + 2 * view.margin_px, 120 + 2 * view.margin_px + view.panel_px)
    field_bottom = view.margin_px + 120
    assert view.to_px(0.0, 0.0) == (view.margin_px, field_bottom)
    x, y = view.to_px(24.0, 12.0)
    assert x == view.margin_px + 240 and y == view.margin_px


def test_rendered_map_shows_targets_trajectory_and_drops(tmp_path):
    run = replay.load_run(_write_run(tmp_path))
    start = replay.match_start(run, FLOOR)
    view = replay.MapView(px_per_m=20)
    img = replay.render_map(view, LAYOUT, run, start)
    assert img.shape == (view.size[1], view.size[0], 3)
    f3 = LAYOUT.target("F3")  # never overflown, so neither path nor markers cover it
    px, py = view.to_px(f3.x, f3.y)
    colour = tuple(int(COLOR_HEX[f3.color][i : i + 2], 16) for i in (5, 3, 1))  # BGR
    assert np.abs(img[py, px].astype(int) - colour).max() < 40
    early = replay.render_map(view, LAYOUT, run, start, until_s=5.0)
    assert np.count_nonzero(np.any(img != early, axis=2)) > 0  # the path grows with time


def test_cli_writes_map_video_and_alignment(tmp_path, capsys):
    (tmp_path / "run").mkdir()
    run_dir = _write_run(tmp_path / "run")
    out = tmp_path / "out"
    assert replay.main([str(run_dir), "--out", str(out), "--fps", "5", "--speed", "20"]) == 0
    assert cv2.imread(str(out / "map.png")) is not None
    cap = cv2.VideoCapture(str(out / "map.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 10
    summary = json.loads((out / "alignment.json").read_text())
    assert summary["hits"][0]["target"] == "F1" and summary["max_release_to_target_m"] < 0.1
    assert "F1" in capsys.readouterr().out
