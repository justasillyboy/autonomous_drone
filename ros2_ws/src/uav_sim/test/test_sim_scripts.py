"""Run the real orchestration scripts against a controlled Docker executable."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
pytestmark = pytest.mark.skipif(
    not (ROOT / "scripts/sim_smoke.sh").exists(),
    reason="repository shell scripts are tested by Python CI",
)


@pytest.fixture
def docker_stub(tmp_path):
    binary = tmp_path / "bin"
    binary.mkdir()
    docker = binary / "docker"
    docker.write_text(
        """#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
out = next(pathlib.Path(a[:-9]) for a in args if a.endswith(':/results'))
out.mkdir(parents=True, exist_ok=True)
if 'uav_sim.report' in args:
    from uav_sim.report import main
    raise SystemExit(main([str(out), '--out', str(out / 'report.md'), '--require-complete']))
if 'direction_check' in args or 'mode:=direction_check' in args:
    if os.environ.get('STUB_DIRECTION') != 'missing':
        (out / 'direction_check.json').write_text(json.dumps({'passed': True}))
    raise SystemExit(int(os.environ.get('STUB_DIRECTION_RC', '124')))
if 'sim.launch.py' not in args:
    raise SystemExit(0)
seed = int(next(a.split(':=')[1] for a in args if a.startswith('seed:=')))
if os.environ.get('STUB_MATCH') == 'missing':
    raise SystemExit(1)
r = {'scenario': f'qualifier-{seed:05d}', 'round': 'qualifier', 'score': 200,
     'finished': True, 'takeoff': True, 'elapsed_s': 110, 'balls_dropped': 5,
     'targets_hit': ['F1', 'F2', 'F3', 'F4', 'F5'], 'targets_missed': [],
     'landed_on_helipad': True, 'failures': []}
if os.environ.get('STUB_MATCH') == 'failed':
    r.update(score=0, takeoff=False, finished=False, targets_hit=[],
             targets_missed=['F1','F2','F3','F4','F5'], landed_on_helipad=False,
             failures=['no_takeoff','targets_missed','timeout'])
(out / f'qualifier-{seed:05d}.json').write_text(json.dumps(r))
raise SystemExit(int(os.environ.get('STUB_MATCH_RC', '124')))
"""
    )
    docker.chmod(0o755)
    env = {**os.environ, "PATH": f"{binary}:{os.environ['PATH']}"}
    env["PYTHONPATH"] = str(ROOT / "ros2_ws/src/uav_sim")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/model.onnx").touch()
    return tmp_path, env


def _run(script, folder, env, *args):
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / script), *args],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_smoke_rejects_a_failed_match_even_when_referee_wrote_json(docker_stub):
    folder, env = docker_stub
    result = _run("sim_smoke.sh", folder, env | {"STUB_MATCH": "failed"}, "test", "model.onnx")
    assert result.returncode != 0, result.stdout


def test_smoke_uses_fresh_results_and_rejects_an_absent_direction_check(docker_stub):
    folder, env = docker_stub
    results = folder / "results"
    results.mkdir()
    (results / "direction_check.json").write_text('{"passed": true}')
    result = _run("sim_smoke.sh", folder, env | {"STUB_DIRECTION": "missing"}, "test", "model.onnx")
    assert result.returncode != 0, result.stdout


def test_smoke_rejects_process_crashes_with_apparently_valid_results(docker_stub):
    folder, env = docker_stub
    result = _run("sim_smoke.sh", folder, env | {"STUB_MATCH_RC": "1"}, "test", "model.onnx")
    assert result.returncode != 0, result.stdout


def test_smoke_accepts_complete_results_after_the_planned_launch_timeout(docker_stub):
    folder, env = docker_stub
    result = _run("sim_smoke.sh", folder, env, "test", "model.onnx")
    assert result.returncode == 0, result.stdout + result.stderr


def test_monte_carlo_records_missing_attempts_and_returns_failure(docker_stub):
    folder, env = docker_stub
    result = _run("run_monte_carlo.sh", folder, env | {"STUB_MATCH": "missing"}, "2", "qualifier")
    assert result.returncode != 0, result.stdout + result.stderr
    manifests = list((folder / "results").rglob("attempts.json"))
    assert len(manifests) == 1
    attempts = json.loads(manifests[0].read_text())
    assert [a["scenario"] for a in attempts] == ["qualifier-00000", "qualifier-00001"]
    report = (manifests[0].parent / "report.md").read_text()
    assert "(2 runs)" in report and "result_missing" in report


@pytest.mark.parametrize("args", [("0", "qualifier"), ("2", "unknown"), ("2", "finals", "-1")])
def test_monte_carlo_rejects_invalid_batch_inputs(docker_stub, args):
    folder, env = docker_stub
    result = _run("run_monte_carlo.sh", folder, env, *args)
    assert result.returncode != 0
    assert not list((folder / "results").rglob("*.log"))
