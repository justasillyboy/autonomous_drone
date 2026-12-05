"""One bounded Kaggle GPU epoch; never run training on a laptop or Pi.

Attach the reviewed private bundle and use its hash-pinned notebook bootstrap.
A failed stage still archives its logs. Inspect run-result.json, not just the UI.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import platform
import shutil
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path


def require_kaggle() -> None:
    if platform.system() != "Linux" or not all(
        Path(p).is_dir() for p in ("/kaggle/input", "/kaggle/working")
    ):
        raise RuntimeError("Actual training is restricted to Kaggle; no local fallback")


def archive_results(work: Path, destination: Path) -> None:
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(work.rglob("*")):
            relative = path.relative_to(work)
            if path.is_symlink() or not path.is_file():
                continue
            if (
                relative.parts[0] == "runs"
                and ("/data/" not in f"/{relative}/" or path.name == "domain_manifest.json")
            ) or (len(relative.parts) == 1 and path.suffix in {".log", ".json"}):
                archive.write(path, relative)


def main() -> None:
    require_kaggle()
    manifests = list(Path("/kaggle/input").rglob("training-input-hashes.json"))
    if len(manifests) != 1:
        raise ValueError("Attach exactly one reviewed training input bundle")
    source = manifests[0].parent
    hashes = json.loads(manifests[0].read_text())
    work = Path("/kaggle/working/uav-e1-smoke")
    work.mkdir(exist_ok=False)  # each attempt needs a fresh saved execution
    spec = importlib.util.spec_from_file_location(
        "process_runner", source / "helpers/process_runner.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    result = {"status": "failed", "started_utc": datetime.now(UTC).isoformat()}
    try:
        for relative, expected in hashes.items():
            origin = source / relative
            if not origin.resolve().is_relative_to(source.resolve()):
                raise ValueError(f"Input path escapes bundle: {relative}")
            if runner.sha256(origin) != expected:
                raise ValueError(f"Changed input: {relative}")
            target = work / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, target)
        runner.write_json(work / "verified-inputs.json", hashes)
        job = json.loads((work / "job.json").read_text())
        result["job"] = job
        os.environ.update(YOLO_AUTOINSTALL="false", WANDB_MODE="disabled")
        runner.run_logged(
            "gpu-preflight",
            [
                sys.executable,
                "-c",
                "import torch; assert torch.cuda.is_available(), 'GPU required'; "
                "print(torch.__version__, torch.cuda.get_device_name(0))",
            ],
            work,
            60,
        )
        runner.run_logged(
            "install",
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "ultralytics==8.4.187",
                "onnx==1.23.2",
                "onnxruntime==1.31.0",
                "onnxslim==0.1.98",
                *[str(p) for p in sorted((work / "wheels").glob("*.whl"))],
            ],
            work,
            600,
        )
        runner.run_logged("versions", [sys.executable, "-m", "pip", "freeze"], work, 60)
        runner.run_logged(
            "train-export-evaluate",
            [
                sys.executable,
                "-m",
                "uav_ml.train",
                "configs/e1_pipeline_smoke.yaml",
                "--dataset",
                "dataset",
                "--split",
                "split.json",
                "--runs",
                "runs",
            ],
            work,
            job["training_limit_s"],
        )
        experiment = work / "runs/e1_pipeline_smoke"
        counts = json.loads((experiment / "data/domain_manifest.json").read_text())["counts"]
        if counts != job["expected_counts"]:
            raise ValueError(f"Unexpected membership: {counts}")
        with (experiment / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        report = json.loads((experiment / "seed0/eval_test.json").read_text())
        if len(rows) != 1 or report["images"] != counts["test"]:
            raise ValueError("Incomplete seed summary or frozen evaluation")
        runner.run_logged(
            "check-onnx",
            [
                sys.executable,
                "-c",
                "import onnx; onnx.checker.check_model("
                "'runs/e1_pipeline_smoke/seed0/weights/best.onnx')",
            ],
            work,
            60,
        )
        result.update(status="one-epoch pipeline smoke passed; not a full E1 study", counts=counts)
    except (Exception, KeyboardInterrupt) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["finished_utc"] = datetime.now(UTC).isoformat()
        result["artifact_sha256"] = {
            str(p.relative_to(work)): runner.sha256(p)
            for p in sorted((work / "runs").rglob("*"))
            if p.is_file()
            and not p.is_symlink()
            and ("/data/" not in str(p) or p.name == "domain_manifest.json")
        }
        runner.write_json(work / "run-result.json", result)
        destination = work.parent / "uav-e1-smoke-results.zip"
        archive_results(work, destination)
        print(json.dumps(result, indent=2), flush=True)
        print(f"Saved {destination.name}; SHA256 {runner.sha256(destination)}", flush=True)
    if result["status"] == "failed":
        raise RuntimeError(result["error"])


if __name__ == "__main__":
    main()
