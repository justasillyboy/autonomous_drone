"""Exercise the image install boundary without downloading or installing a vendor SDK."""

import os
import subprocess
from pathlib import Path

import pytest

INSTALLER = Path(__file__).parents[2] / "docker/install_hailort.sh"


def run_install(tmp_path, *, wheels=True, pip_status=0, import_status=0):
    wheel_dir = tmp_path / "vendor wheels"
    wheel_dir.mkdir()
    if wheels:
        (wheel_dir / "hailort-test.whl").write_bytes(b"test boundary only")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python3"
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ]; then\n'
        "  echo installer-boundary >&2\n"
        '  exit "$PIP_STATUS"\n'
        "fi\n"
        "echo native-import-boundary >&2\n"
        'exit "$IMPORT_STATUS"\n'
    )
    python.chmod(0o755)
    return subprocess.run(
        ["bash", str(INSTALLER), str(wheel_dir)],
        env=os.environ
        | {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PIP_STATUS": str(pip_status),
            "IMPORT_STATUS": str(import_status),
        },
        capture_output=True,
        text=True,
        timeout=5,
    )


def test_no_optional_wheels_explicitly_reports_accelerator_unavailable(tmp_path):
    result = run_install(tmp_path, wheels=False, pip_status=17)
    assert result.returncode == 0
    assert "Hailo integration unavailable" in result.stdout
    assert "installer-boundary" not in result.stderr


@pytest.mark.parametrize("stage", ["install", "native-import"])
def test_sdk_failure_cannot_be_reported_as_success(tmp_path, stage):
    result = run_install(
        tmp_path,
        pip_status=17 if stage == "install" else 0,
        import_status=19 if stage == "native-import" else 0,
    )
    assert result.returncode == (17 if stage == "install" else 19)
    if stage == "install":
        assert "native-import-boundary" not in result.stderr


def test_successful_install_also_checks_native_api_import(tmp_path):
    result = run_install(tmp_path)
    assert result.returncode == 0
    assert "native-import-boundary" in result.stderr
