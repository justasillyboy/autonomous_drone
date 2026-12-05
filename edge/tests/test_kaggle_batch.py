"""Exercise the cloud job's failure boundary without importing the vendor SDK."""

import json
import os
import runpy
import signal
import subprocess
import sys
import time
import zipfile
from contextlib import suppress
from pathlib import Path

import pytest

BATCH_PATH = Path(__file__).parents[1] / "hailo" / "kaggle_dfc54_batch.py"
BATCH = runpy.run_path(BATCH_PATH)


def test_failed_command_retains_log_and_failure_metadata(tmp_path, capsys):
    def fail():
        BATCH["run_logged"](
            "sdk-probe", [sys.executable, "-c", "print('probe sentinel'); exit(7)"], tmp_path, 10
        )

    result = BATCH["preserve_run"](tmp_path, fail)
    assert result["status"] == "failed"
    assert "exit 7" in result["error"]
    with zipfile.ZipFile(tmp_path.parent / "uav-dfc54-results.zip") as archive:
        assert "probe sentinel" in archive.read("sdk-probe.log").decode()
        stages = json.loads(archive.read("stage-results.json"))
        assert stages[0]["returncode"] == 7
        assert json.loads(archive.read("run-result.json"))["status"] == "failed"
    assert "COMPILATION FAILED" in capsys.readouterr().out


def test_timeout_records_124_and_retains_partial_output(tmp_path):
    with pytest.raises(BATCH["StageFailure"], match="exit 124"):
        BATCH["run_logged"](
            "compile",
            [sys.executable, "-u", "-c", "import time; print('before timeout'); time.sleep(60)"],
            tmp_path,
            0.2,
            grace_s=0.2,
        )
    assert "before timeout" in (tmp_path / "compile.log").read_text()
    stage = json.loads((tmp_path / "stage-results.json").read_text())[0]
    assert stage["timed_out"] is True
    assert stage["returncode"] == 124


def test_result_archive_excludes_inputs_and_symlinks(tmp_path):
    for name in ("vendor.whl", "model.onnx", "calibration.npy"):
        (tmp_path / name).write_text("private input")
    (tmp_path / "alias.hef").symlink_to(tmp_path / "vendor.whl")
    for name in ("parsed.har", "compile.log", "job.json", "sdk-requirements.txt"):
        (tmp_path / name).write_text("retained result")
    archive_path = tmp_path.parent / "results.zip"
    BATCH["archive_results"](tmp_path, archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {
            "parsed.har",
            "compile.log",
            "job.json",
            "sdk-requirements.txt",
        }


@pytest.mark.parametrize("cancel", [False, True], ids=["timeout-descendant", "cancel-group"])
def test_interrupted_stage_stops_descendants_before_archiving(tmp_path, cancel):
    heartbeat = tmp_path / "heartbeat"
    leader_file = tmp_path / "leader.pid"
    descendant = (
        "import signal,time; from pathlib import Path; "
        "signal.signal(signal.SIGINT, signal.SIG_IGN); "
        f"p=Path({str(heartbeat)!r})\n"
        "while True:\n p.write_text(str(time.monotonic_ns())); time.sleep(0.02)\n"
    )
    leader = (
        "import os,subprocess,sys,time; from pathlib import Path; "
        f"Path({str(leader_file)!r}).write_text(str(os.getpid())); "
        f"subprocess.Popen([sys.executable,'-c',{descendant!r}]); time.sleep(60)"
    )
    runner = (
        "import runpy,sys; from pathlib import Path; "
        f"m=runpy.run_path({str(BATCH_PATH)!r}); w=Path({str(tmp_path)!r}); "
        "m['preserve_run'](w, lambda: m['run_logged']('compile', "
        f"[sys.executable,'-c',{leader!r}],w,{60 if cancel else 0.6},grace_s=0.2))"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", runner], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        deadline = time.monotonic() + 5
        while not heartbeat.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert heartbeat.exists(), "controlled descendant did not start"
        if cancel:
            parent.send_signal(signal.SIGINT)
        stdout, stderr = parent.communicate(timeout=5)
        assert parent.returncode == 0, stderr
        assert "COMPILATION FAILED" in stdout
        stage = json.loads((tmp_path / "stage-results.json").read_text())[0]
        assert stage["returncode"] == (130 if cancel else 124)
        before = heartbeat.read_text()
        time.sleep(0.12)
        assert heartbeat.read_text() == before, "descendant survived final evidence archival"
    finally:
        if leader_file.exists():
            with suppress(ProcessLookupError):
                os.killpg(int(leader_file.read_text()), signal.SIGKILL)
        if parent.poll() is None:
            parent.kill()
        parent.communicate()
