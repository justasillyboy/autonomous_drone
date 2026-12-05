"""Run as a saved private Kaggle version, not an interactive background process.

The notebook finishes after archiving an explicit success or failure record. A green
Kaggle execution status alone does not mean compilation succeeded: inspect run-result.json.
No UAV application packages are installed in the isolated vendor SDK environment.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import time
import zipfile
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

INPUT_HASHES = {
    "compile_job.py": "0711602f948fbf0eb0661eca1dd49faaa1da2871f03ebcf06ee331d609246de6",
    "job.json": "3bd36266a51e675ccdf8418354cf8eb7840abee447615a60b356439e55158548",
    "model.onnx": "efd7d33a22611f3dd979245d2ed28de753ca27fb974e84f05756efd17af4c875",
    "calibration.npy": "93f9aeb2822a8fcd833cc1afba3ae5b67ff624d1f95c73146e93f127f7c1e92f",
}
WHEEL_NAME = "hailo_dataflow_compiler-5.4.0-py3-none-linux_x86_64.whl"
WHEEL_SHA256 = "d4cdb5419a430e0ca5dc89e73acdd27e6263945268a1a68b72903253e59d0bfc"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class StageFailure(RuntimeError):
    """A failed stage whose raw log and return code have already been saved."""


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stop_group(process: subprocess.Popen, grace_s: float) -> None:
    """Stop descendants too, including when the leader exits before its workers."""
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGINT)
    deadline = time.monotonic() + grace_s
    try:
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run_logged(
    stage: str, command: list[str], work: Path, timeout_s: float, *, grace_s: float = 30
) -> None:
    """Synchronously wait, interrupt the process group on timeout, then kill if needed."""
    print(f"STAGE {stage}: starting (limit {timeout_s}s)", flush=True)
    start = time.monotonic()
    timed_out = False
    interrupted = False
    returncode = 127
    log_path = work / f"{stage}.log"
    with log_path.open("x") as log:
        try:
            process = subprocess.Popen(
                command,
                cwd=work,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                stop_group(process, grace_s)
                returncode = 124
            except KeyboardInterrupt:
                interrupted = True
                stop_group(process, grace_s)
                returncode = 130
        except OSError as exc:
            log.write(str(exc) + "\n")
    records_path = work / "stage-results.json"
    records = json.loads(records_path.read_text()) if records_path.exists() else []
    records.append(
        {
            "stage": stage,
            "command": command,
            "returncode": returncode,
            "timed_out": timed_out,
            "interrupted": interrupted,
            "elapsed_s": round(time.monotonic() - start, 3),
        }
    )
    write_json(records_path, records)
    print(ANSI.sub("", log_path.read_text(errors="replace"))[-2400:], flush=True)
    print(f"STAGE {stage}: exit {returncode}", flush=True)
    if returncode:
        raise StageFailure(f"{stage}: exit {returncode}; see {log_path.name}")


def archive_results(work: Path, destination: Path) -> None:
    """Retain artifacts/metadata, excluding licensed binaries and input tensors."""
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(work.iterdir()):
            if path.is_symlink() or not path.is_file():
                continue
            if (
                path.suffix in {".log", ".har", ".hef", ".json"}
                or path.name == "sdk-requirements.txt"
            ):
                archive.write(path, path.name)


def preserve_run(work: Path, action) -> dict:
    result = {"status": "failed", "started_utc": datetime.now(UTC).isoformat()}
    try:
        result["compile"] = action()
        result["status"] = "compiled; Pi compatibility, accuracy and latency unverified"
    except (Exception, KeyboardInterrupt) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["finished_utc"] = datetime.now(UTC).isoformat()
        write_json(work / "run-result.json", result)
        destination = work.parent / "uav-dfc54-results.zip"
        archive_results(work, destination)
    print("COMPILATION FAILED" if result["status"] == "failed" else "HEF COMPILED", flush=True)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {destination.name}; SHA256 {sha256(destination)}", flush=True)
    return result


def execute_job(work: Path) -> dict:
    sources = list(Path("/kaggle/input").rglob("job.json"))
    wheels = list(Path("/kaggle/input").rglob(WHEEL_NAME))
    if len(sources) != 1 or len(wheels) != 1:
        raise ValueError("Attach only the reviewed private input dataset (one job and one wheel)")
    source, wheel = sources[0].parent, wheels[0]
    for name, expected in INPUT_HASHES.items():
        if sha256(source / name) != expected:
            raise ValueError(f"Changed input: {name}")
        shutil.copy2(source / name, work / name)
    if sha256(wheel) != WHEEL_SHA256:
        raise ValueError("Changed compiler wheel")
    write_json(work / "verified-inputs.json", {**INPUT_HASHES, WHEEL_NAME: WHEEL_SHA256})

    uv_version = subprocess.check_output(["uv", "--version"], text=True).strip()
    match = re.match(r"uv (\d+)\.(\d+)\.(\d+)", uv_version)
    if not match or tuple(map(int, match.groups())) < (0, 13, 4):
        raise RuntimeError("Use trusted uv >=0.13.4 before bootstrapping managed Python")
    sdk = Path("/kaggle/temp/uav-dfc54-sdk")
    run_logged(
        "python-bootstrap", ["uv", "venv", "--python", "3.10", "--seed", str(sdk)], work, 240
    )
    python = str(sdk / "bin/python")
    # The reviewed preflight checks effective RAM, Ubuntu, x86_64, AVX, Python and input hashes.
    run_logged("preflight", [python, "compile_job.py", "--check"], work, 60)
    write_json(work / "bootstrap.json", {"uv": uv_version, "sdk_python": python})
    run_logged("apt-update", ["apt-get", "update", "-qq"], work, 300)
    run_logged(
        "apt-install",
        [
            "env",
            "DEBIAN_FRONTEND=noninteractive",
            "apt-get",
            "install",
            "-y",
            "--no-install-recommends",
            "libgraphviz-dev",
            "graphviz",
            "python3-tk",
            "build-essential",
        ],
        work,
        300,
    )
    run_logged(
        "install-torch",
        [
            python,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "torch==2.9.1",
            "torchvision==0.24.1",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        ],
        work,
        1200,
    )
    run_logged(
        "install-sdk", [python, "-m", "pip", "install", "--no-cache-dir", str(wheel)], work, 1800
    )
    run_logged("pip-check", [python, "-m", "pip", "check"], work, 60)
    run_logged("pip-freeze", [python, "-m", "pip", "freeze"], work, 60)
    shutil.copy2(work / "pip-freeze.log", work / "sdk-requirements.txt")
    run_logged(
        "sdk-probe",
        [
            python,
            "-u",
            "-c",
            (
                "import importlib.metadata; "
                "print('DFC', importlib.metadata.version('hailo-dataflow-compiler')); "
                "from hailo_sdk_client import ClientRunner; ClientRunner(hw_arch='hailo10h'); "
                "print('ClientRunner hailo10h constructed')"
            ),
        ],
        work,
        180,
    )
    with (work / "attempt-started.json").open("x") as marker:
        json.dump(
            {
                "attempt": 2,
                "reason": "interactive attempt workspace expired before artifact recovery",
                "compile_limit_seconds": 3600,
                "allocator": "standard",
                "automatic_retries": False,
                "started_utc": datetime.now(UTC).isoformat(),
            },
            marker,
            indent=2,
        )
    run_logged("compile", [python, "-u", "compile_job.py"], work, 3600)
    compiled = json.loads((work / "compile-result.json").read_text())
    hef = work / compiled["output"]
    if not hef.is_file() or sha256(hef) != compiled["output_sha256"]:
        raise ValueError("Missing or changed compiled HEF")
    return compiled


def main() -> dict:
    work = Path("/kaggle/working/uav-dfc54-batch-attempt-2")
    work.mkdir(exist_ok=False)
    return preserve_run(work, lambda: execute_job(work))


if __name__ == "__main__":
    main()
