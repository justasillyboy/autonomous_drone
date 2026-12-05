"""uav-ml-train: train one experiment config on every seed, then evaluate and export.

    uv run --with ultralytics uav-ml-train ml/configs/train/e1_real_50.yaml \
        --dataset <unzipped dataset-real-286> --runs runs/

For each seed: build the YOLO folder for the config's train_fraction, train with Ultralytics,
evaluate best.pt on the frozen test split with uav-ml-eval (bootstrap CIs) and export ONNX.
Results go to <runs>/<experiment>/seed<k>/ and a summary CSV per experiment. Needs a GPU in
practice (Colab / Kaggle, see ml/notebooks/train_colab.ipynb); Ultralytics is imported only
here so the rest of uav_ml stays light.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path

import yaml

from uav_ml.build_dataset import build
from uav_ml.domains import build_domains

SPLIT = Path(__file__).resolve().parents[3] / "ml" / "configs" / "splits" / "real-286.json"
NOT_ULTRALYTICS = ("inherit", "train_fraction", "seeds", "auxiliary_loss", "extra_domains")


def _read_config(path: Path, ancestors: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in ancestors:
        raise ValueError(f"{path}: inheritance cycle")
    cfg = yaml.safe_load(path.read_text())
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: experiment must be a mapping")
    parent = cfg.get("inherit")
    if parent is not None and (not isinstance(parent, str) or not parent.strip()):
        raise ValueError(f"{path}: inherit needs a nonempty YAML path")
    if "extra_domains" in cfg:
        domains = cfg["extra_domains"]
        if not isinstance(domains, dict) or any(
            key not in ("synthetic", "gazebo") or not isinstance(value, str) or not value.strip()
            for key, value in domains.items()
        ):
            raise ValueError(f"{path}: extra_domains needs synthetic/gazebo root paths")
        cfg["extra_domains"] = {
            key: str((path.parent / value).resolve()) for key, value in domains.items()
        }
    if parent:
        base = _read_config(path.parent / parent, (*ancestors, path))
        cfg = {**base, **{k: v for k, v in cfg.items() if k != "inherit"}}
    return cfg


def _train_fraction(cfg: dict, context: str) -> float:
    fraction = cfg.get("train_fraction", 1.0)
    if (
        type(fraction) not in (int, float)
        or not 0.0 <= fraction <= 1.0
        or (fraction == 0.0 and not cfg.get("extra_domains"))
    ):
        raise ValueError(
            f"{context}: train_fraction needs a number in [0, 1]; zero requires extra_domains"
        )
    return float(fraction)


def load_config(path: Path) -> dict:
    """Merge inheritance, retaining domain paths relative to their declaring file."""
    cfg = _read_config(Path(path))
    _train_fraction(cfg, str(path))
    if not isinstance(cfg.get("model"), str) or not cfg["model"].strip():
        raise ValueError(f"{path}: model must be a nonempty model name or path")
    seeds = cfg.get("seeds", [0])
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError(f"{path}: seeds needs unique nonnegative integers")
    if "auxiliary_loss" in cfg:
        aux = cfg["auxiliary_loss"]
        if (
            not isinstance(aux, dict)
            or set(aux) - {"boundary", "dice"}
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in aux.values()
            )
        ):
            raise ValueError(
                f"{path}: auxiliary_loss needs finite nonnegative boundary/dice weights"
            )
    return cfg


def ultralytics_args(cfg: dict, data_yaml: Path, run_dir: Path, seed: int) -> dict:
    args = {k: v for k, v in cfg.items() if k not in NOT_ULTRALYTICS and k != "model"}
    return args | {
        "data": str(data_yaml.resolve()),
        "project": str(run_dir.parent.resolve()),
        "name": run_dir.name,
        "seed": seed,
        "deterministic": True,
        "exist_ok": True,
    }


def prepare_data(cfg: dict, dataset: Path, split: Path, out: Path) -> dict:
    """Build audited training membership; cfg is a loaded experiment configuration."""
    fraction = _train_fraction(cfg, "training configuration")
    extra = cfg.get("extra_domains", {})
    marker = out / "domain_manifest.json"
    if extra or marker.exists() or marker.is_symlink():
        return build_domains(dataset, split, out, fraction, {k: Path(v) for k, v in extra.items()})
    counts = build(dataset, split, out, fraction)
    return counts | {"train_by_domain": {"real": counts["train"], "synthetic": 0, "gazebo": 0}}


def run(config: Path, dataset: Path, runs: Path, split: Path = SPLIT) -> list[dict]:
    cfg = load_config(config)
    name = config.stem
    data = runs / name / "data"
    counts = prepare_data(cfg, dataset, split, data)

    from ultralytics import YOLO  # optional, heavy; verified inputs first

    from uav_ml import evaluate

    rows = []
    for seed in cfg.get("seeds", [0]):
        run_dir = runs / name / f"seed{seed}"
        model = YOLO(cfg["model"])
        aux = cfg.get("auxiliary_loss", {})
        boundary, dice = aux.get("boundary", 0.0), aux.get("dice", 0.0)
        if boundary or dice:
            from uav_ml.loss import register_auxiliary_loss

            register_auxiliary_loss(model, boundary, dice)
        model.train(**ultralytics_args(cfg, data / "data.yaml", run_dir, seed))
        best = run_dir / "weights" / "best.pt"
        # Evaluate the deployed graph at its configured input size. Evaluating the .pt
        # first silently uses UltralyticsBackend's default 640 even for a 320 export.
        exported = Path(
            YOLO(str(best)).export(format="onnx", imgsz=cfg["imgsz"], opset=17, simplify=True)
        )
        report = run_dir / "eval_test.json"
        evaluate.main(["--weights", str(exported), "--dataset", str(dataset), "--split", str(split),
                       "--out", str(report)])  # fmt: skip
        r = json.loads(report.read_text())
        rows.append(
            {
                "experiment": name,
                "seed": seed,
                "model": cfg["model"],
                "train_fraction": cfg.get("train_fraction", 1.0),
                "train_real": counts["train_by_domain"]["real"],
                "train_synthetic": counts["train_by_domain"]["synthetic"],
                "train_gazebo": counts["train_by_domain"]["gazebo"],
                "boundary_weight": boundary,
                "dice_weight": dice,
                "mask_ap50": r["mask_ap50"]["value"],
                "mask_ap50_95": r["mask_ap50_95"]["value"],
                "boundary_f1": r["boundary_f1"]["mean"],
            }
        )
    with (runs / name / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover
    parser = argparse.ArgumentParser(prog="uav-ml-train", description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--split", type=Path, default=SPLIT)
    args = parser.parse_args(argv)
    for row in run(args.config, args.dataset, args.runs, args.split):
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
