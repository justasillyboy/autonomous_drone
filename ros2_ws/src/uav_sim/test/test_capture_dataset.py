import contextlib
import json
import os
import signal
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest


def _write_native(scene, *, counter=2, empty=False):
    images, maps = scene / "native/images", scene / "native/labels_maps"
    images.mkdir(parents=True)
    maps.mkdir(parents=True)
    labels = np.zeros((480, 640, 3), np.uint8)
    if not empty:
        labels[200:240, 300:340] = (1, 0, 1)
    assert cv2.imwrite(str(images / f"image_{counter:07d}.png"), np.full_like(labels, 128))
    assert cv2.imwrite(str(maps / f"labels_{counter:07d}.png"), labels)


def test_capture_retains_rejected_attempt_and_finishes_exact_audited_count(tmp_path, monkeypatch):
    from uav_sim import capture_dataset as module

    def renderer(world, timeout_s):
        seed = json.loads((world.parent / "capture.json").read_text())["seed"]
        if seed == 1000:
            raise module.CaptureError("renderer did not provide a paired map")
        _write_native(world.parent)
        return {"returncode": 0}

    monkeypatch.setattr(module, "render_scene", renderer)
    out = tmp_path / "domain"
    result = module.capture_dataset(out, count=2, first_seed=1000, max_attempts=3)
    assert result["class_names"] == ["circle", "semicircle", "H_landing"]
    assert [row["seed"] for row in result["samples"]] == [1001, 1002]
    assert len(result["attempts"]) == 3
    assert result["attempts"][0]["status"] == "rejected"
    assert (out / "attempts/scene-01000/capture.json").exists()
    assert json.loads((out / "manifest.json").read_text()) == result
    assert len(list((out / "images").glob("*.png"))) == 2
    before = (out / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        module.capture_dataset(out, count=2, first_seed=1000, max_attempts=3)
    assert (out / "manifest.json").read_bytes() == before


@pytest.mark.parametrize("problem", ["empty", "wrong_counter", "timeout"])
def test_failed_capture_is_bounded_and_never_publishes_dataset_manifest(
    tmp_path, monkeypatch, problem
):
    from uav_sim import capture_dataset as module

    def renderer(world, timeout_s):
        if problem == "timeout":
            raise module.CaptureError("timed out")
        _write_native(world.parent, empty=problem == "empty")
        if problem == "wrong_counter":
            path = world.parent / "native/labels_maps/labels_0000002.png"
            path.rename(path.with_name("labels_0000003.png"))
        return {"returncode": 0}

    monkeypatch.setattr(module, "render_scene", renderer)
    out = tmp_path / "domain"
    with pytest.raises(module.CaptureError, match="1"):
        module.capture_dataset(out, count=1, max_attempts=1)
    assert not (out / "manifest.json").exists()
    ledger = json.loads((out / "capture-attempts.json").read_text())
    assert len(ledger["attempts"]) == 1 and ledger["attempts"][0]["status"] == "rejected"
    assert (out / "attempts/scene-01000/training.sdf").exists()


@pytest.mark.parametrize(
    "kwargs", [{"count": 0}, {"count": True}, {"count": 2, "max_attempts": 1}, {"first_seed": 100}]
)
def test_capture_invalid_configuration_rejects_before_writes(tmp_path, kwargs):
    from uav_sim import capture_dataset as module

    out = tmp_path / "domain"
    with pytest.raises(ValueError):
        module.capture_dataset(out, **({"count": 1} | kwargs))
    assert not out.exists()


def test_renderer_timeout_reaps_its_real_process_group(tmp_path, monkeypatch):
    from uav_sim import capture_dataset as module

    world = tmp_path / "training.sdf"
    world.write_text("unused by the controlled external renderer")
    original = subprocess.Popen
    children = []

    def external_renderer(_command, **kwargs):
        child = original([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(module.subprocess, "Popen", external_renderer)
    start = time.monotonic()
    try:
        with pytest.raises(module.CaptureError, match="timed out"):
            module.render_scene(world, timeout_s=0.2)
        assert time.monotonic() - start < 5
        with pytest.raises(ProcessLookupError):
            os.kill(children[0].pid, 0)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()


@pytest.mark.parametrize(
    "subscriber_fails,probe_race", [(False, False), (True, False), (True, True)]
)
def test_renderer_owns_sensor_subscription_and_reaps_both_processes(
    tmp_path, monkeypatch, subscriber_fails, probe_race
):
    # Without a live subscriber in the same partition, Sensors8 never saves frames.
    # A controlled external CLI reproduces that boundary with real processes/files.
    from uav_sim import capture_dataset as module

    executable = tmp_path / "gz"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json,os,pathlib,sys,time\n"
        "role=sys.argv[1];root=pathlib.Path.cwd()\n"
        "(root/(role+'.pid')).write_text(str(os.getpid()))\n"
        "partition=os.environ['GZ_PARTITION']\n"
        "if role=='topic':\n"
        "    if os.environ.get('UAV_TEST_SUBSCRIBER_FAIL'): sys.exit(17)\n"
        "    if '/training_segmentation/camera_info' not in sys.argv: sys.exit(18)\n"
        "    (root/'subscription.json').write_text(json.dumps({'partition':partition}))\n"
        "    while True: time.sleep(.02)\n"
        "while not (root/'subscription.json').exists(): time.sleep(.02)\n"
        "assert json.loads((root/'subscription.json').read_text())['partition']==partition\n"
        "import cv2,numpy as np\n"
        "image=np.full((20,30,3),128,np.uint8)\n"
        "for folder,prefix in [('images','image'),('labels_maps','labels')]:\n"
        "    (root/'native'/folder).mkdir(parents=True)\n"
        "    for n in (0,1): cv2.imwrite(str(root/'native'/folder/f'{prefix}_{n:07d}.png'),image)\n"
        "while True: time.sleep(.02)\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    if subscriber_fails:
        monkeypatch.setenv("UAV_TEST_SUBSCRIBER_FAIL", "1")
    if probe_race:
        killpg = os.killpg
        injected = False

        def zombie_race(group, signum):
            nonlocal injected
            if signum == 0 and not injected:
                injected = True
                time.sleep(0.05)  # leader exits between poll() and killpg(0)
                raise PermissionError(1, "Darwin zombie-only group")
            return killpg(group, signum)

        monkeypatch.setattr(os, "killpg", zombie_race)
    world = tmp_path / "training.sdf"
    world.write_text("controlled external renderer")
    if subscriber_fails:
        with pytest.raises(module.CaptureError, match="subscriber exited 17"):
            module.render_scene(world, timeout_s=3)
    else:
        result = module.render_scene(world, timeout_s=3)
        assert len(module._pairs(tmp_path)) == 2
        assert result["wall_s"] < 3
    for role in ("sim", "topic"):
        pid = int((tmp_path / f"{role}.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.parametrize("launcher_exits_early", [True, False])
def test_renderer_cleans_descendants_after_launcher_exit(
    tmp_path, monkeypatch, launcher_exits_early
):
    from uav_sim import capture_dataset as module

    world = tmp_path / "training.sdf"
    world.write_text("controlled external renderer")
    marker = tmp_path / "descendant.pid"
    original = subprocess.Popen
    launchers = []
    child_code = (
        "import os,pathlib,signal,time;signal.signal(signal.SIGINT,signal.SIG_IGN);"
        f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()));time.sleep(30)"
    )
    launcher_code = (
        "import pathlib,subprocess,sys,time;"
        f"subprocess.Popen([sys.executable,'-c',{child_code!r}]);"
        f"marker=pathlib.Path({str(marker)!r});"
        "\nwhile not marker.exists(): time.sleep(0.01)\n"
        + ("" if launcher_exits_early else "time.sleep(30)\n")
    )

    def external_renderer(_command, **kwargs):
        launcher = original([sys.executable, "-c", launcher_code], **kwargs)
        launchers.append(launcher)
        return launcher

    try:
        with monkeypatch.context() as patch:
            patch.setattr(module.subprocess, "Popen", external_renderer)
            patch.setattr(module, "_STOP_GRACE_S", 0.2, raising=False)
            with pytest.raises(module.CaptureError):
                module.render_scene(world, timeout_s=0.5)
        pid = int(marker.read_text())
        deadline = time.monotonic() + 2
        while True:
            probe = original(
                ["ps", "-p", str(pid), "-o", "stat="],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            state = probe.communicate(timeout=2)[0].strip()
            if not state or state.startswith("Z"):
                break  # a reparented zombie is no longer a running renderer
            if time.monotonic() >= deadline:
                pytest.fail(f"renderer descendant {pid} survived launcher cleanup")
            time.sleep(0.02)
    finally:
        for launcher in launchers:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(launcher.pid, signal.SIGKILL)
            launcher.wait()
