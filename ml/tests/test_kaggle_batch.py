"""Batch artifact checks only; no framework import or model training."""

import importlib.util
import zipfile
from pathlib import Path

import pytest


@pytest.fixture
def batch():
    path = Path(__file__).parents[1] / "notebooks/kaggle_e1_smoke.py"
    spec = importlib.util.spec_from_file_location("kaggle_e1_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_non_kaggle_host_stops_before_any_training_setup(batch, monkeypatch):
    monkeypatch.setattr(batch.platform, "system", lambda: "Darwin")
    with pytest.raises(RuntimeError, match="Kaggle; no local fallback"):
        batch.main()


@pytest.mark.parametrize("status", ["failed", "passed"])
def test_archive_retains_domain_audit_and_failure_logs_without_copied_inputs(
    batch, tmp_path, status
):
    work = tmp_path / "work"
    files = {
        "run-result.json": f'{{"status":"{status}"}}',
        "train-export-evaluate.log": "stage output",
        "runs/smoke/data/domain_manifest.json": "membership audit",
        "runs/smoke/data/images/train/image.jpg": "private image",
        "runs/smoke/data/labels/train/image.txt": "private label",
        "runs/smoke/seed0/weights/best.pt": "fake artifact, not a model",
        "dataset/images/image.jpg": "private raw image",
        "models/nano-synthetic.pt": "input checkpoint",
        "wheels/package.whl": "input wheel",
    }
    for name, value in files.items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    (work / "runs/smoke/seed0/raw.jpg").symlink_to(work / "dataset/images/image.jpg")
    archive = tmp_path / "results.zip"
    batch.archive_results(work, archive)
    with zipfile.ZipFile(archive) as result:
        assert set(result.namelist()) == {
            "run-result.json",
            "train-export-evaluate.log",
            "runs/smoke/data/domain_manifest.json",
            "runs/smoke/seed0/weights/best.pt",
        }
        assert result.read("run-result.json").decode() == files["run-result.json"]
