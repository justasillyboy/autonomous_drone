"""Training consumes audited E1 domains without leaking metadata to Ultralytics."""

import json

import cv2
import numpy as np
import pytest
import yaml
from uav_ml import train
from uav_ml.splits import make_split
from uav_ml.synth import write_dataset


@pytest.fixture
def sources(tmp_path):
    root = tmp_path / "real"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for frame in [0, 2, 4, 6, 36, 45]:
        stem = f"real_frame_{frame:04d}"
        cv2.imwrite(
            str(root / "images" / f"{stem}.png"), np.full((12, 16, 3), frame + 10, np.uint8)
        )
        (root / "labels" / f"{stem}.txt").write_text("0 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n")
    split = tmp_path / "split.json"
    split.write_text(json.dumps(make_split(root)))
    synthetic = tmp_path / "synthetic"
    write_dataset(synthetic, 1, first_seed=12)
    return root, split, synthetic


def config(tmp_path, **fields):
    p = tmp_path / "experiment.yaml"
    p.write_text(yaml.safe_dump({"model": "m.pt", **fields}))
    return p


def test_inherited_domain_paths_keep_declaring_yaml_origin_across_cwd(tmp_path, monkeypatch):
    folder = tmp_path / "configs"
    (folder / "nested").mkdir(parents=True)
    (folder / "base.yaml").write_text("model: m.pt\nextra_domains:\n  synthetic: ../source/synth\n")
    child = folder / "nested/child.yaml"
    child.write_text("inherit: ../base.yaml\ntrain_fraction: 0\n")
    monkeypatch.chdir(folder / "nested")
    cfg = train.load_config(child)
    assert cfg["extra_domains"] == {"synthetic": str(tmp_path / "source/synth")}
    assert cfg["train_fraction"] == 0


@pytest.mark.parametrize(
    "domains", [[], None, {"validation": "x"}, {"synthetic": ""}, {"synthetic": 3}]
)
def test_invalid_domain_mapping_fails_before_training(tmp_path, domains):
    with pytest.raises(ValueError, match="extra_domains"):
        train.load_config(config(tmp_path, extra_domains=domains))


@pytest.mark.parametrize("domains", [{}, None])
def test_zero_real_budget_requires_extras(tmp_path, domains):
    fields = {"train_fraction": 0}
    if domains is not None:
        fields["extra_domains"] = domains
    with pytest.raises(ValueError, match="train_fraction"):
        train.load_config(config(tmp_path, **fields))


def test_inheritance_cycles_have_a_clear_error(tmp_path):
    path = config(tmp_path, inherit="experiment.yaml")
    with pytest.raises(ValueError, match="inheritance cycle"):
        train.load_config(path)


@pytest.mark.parametrize("text", ["- invalid\n", ""])
def test_invalid_or_empty_experiment_fails_clearly(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=r"mapping|model"):
        train.load_config(path)


def test_domain_metadata_does_not_reach_model_training_arguments(tmp_path):
    args = train.ultralytics_args(
        {"model": "m.pt", "extra_domains": {"synthetic": "source"}, "train_fraction": 0},
        tmp_path / "data.yaml",
        tmp_path / "run",
        0,
    )
    assert "extra_domains" not in args


@pytest.mark.parametrize("fraction,real_count", [(0, 0), (0.25, 1)])
def test_prepare_domains_preserves_real_evaluation_and_returns_actual_counts(
    tmp_path, sources, fraction, real_count
):
    real, split, synthetic = sources
    cfg = train.load_config(
        config(tmp_path, train_fraction=fraction, extra_domains={"synthetic": str(synthetic)})
    )
    out = tmp_path / "prepared"
    counts = train.prepare_data(cfg, real, split, out)
    assert counts == {
        "train": real_count + 1,
        "val": 1,
        "test": 1,
        "train_by_domain": {"real": real_count, "synthetic": 1, "gazebo": 0},
    }
    assert [p.name for p in (out / "images/val").iterdir()] == ["real_frame_0036.png"]
    assert [p.name for p in (out / "images/test").iterdir()] == ["real_frame_0045.png"]
    manifest = json.loads((out / "domain_manifest.json").read_text())
    assert manifest["counts"] == counts


def test_real_only_preparation_keeps_legacy_builder(tmp_path, sources):
    real, split, _ = sources
    out = tmp_path / "prepared"
    counts = train.prepare_data({"train_fraction": 0.25}, real, split, out)
    assert counts["train_by_domain"] == {"real": 1, "synthetic": 0, "gazebo": 0}
    assert not (out / "domain_manifest.json").exists()


@pytest.mark.parametrize("seeds", [[], [0, 0], [True], [-1], ["0"], None])
def test_seeds_are_nonempty_unique_nonnegative_integers(tmp_path, seeds):
    with pytest.raises(ValueError, match="seeds"):
        train.load_config(config(tmp_path, seeds=seeds))


def test_real_only_rebuild_updates_existing_domain_provenance(tmp_path, sources):
    real, split, synthetic = sources
    out = tmp_path / "prepared"
    train.prepare_data({"extra_domains": {"synthetic": str(synthetic)}}, real, split, out)
    counts = train.prepare_data({}, real, split, out)
    manifest = json.loads((out / "domain_manifest.json").read_text())
    assert manifest["counts"] == counts
    assert counts["train_by_domain"] == {"real": 4, "synthetic": 0, "gazebo": 0}
    assert not list((out / "images/train").glob("synthetic_*"))


def test_training_runs_synthetic_only_with_real_evaluation_and_count_summary(
    tmp_path, sources, monkeypatch
):
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from uav_ml import evaluate

    real, split, synthetic = sources
    cfg = config(
        tmp_path,
        train_fraction=0,
        extra_domains={"synthetic": str(synthetic)},
        seeds=[2, 7],
        imgsz=64,
    )

    class YOLO:
        def __init__(self, weights):
            self.weights = Path(weights)

        def train(self, **kwargs):
            folder = Path(kwargs["project"]) / kwargs["name"] / "weights"
            folder.mkdir(parents=True)
            (folder / "best.pt").write_bytes(b"checkpoint")

        def export(self, **kwargs):
            out = self.weights.with_suffix(".onnx")
            out.write_bytes(b"deployment")
            return str(out)

    class EmptyBackend:
        def infer(self, frame):
            return []

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=YOLO))
    monkeypatch.setattr(evaluate, "load_backend", lambda weights, conf: EmptyBackend())
    runs = tmp_path / "runs"
    rows = train.run(cfg, real, runs, split)
    assert [r["seed"] for r in rows] == [2, 7]
    assert all(
        (r["train_real"], r["train_synthetic"], r["train_gazebo"]) == (0, 1, 0) for r in rows
    )
    manifest = json.loads((runs / "experiment/data/domain_manifest.json").read_text())
    assert manifest["counts"]["train_by_domain"] == {"real": 0, "synthetic": 1, "gazebo": 0}
    for seed in [2, 7]:
        report = json.loads((runs / f"experiment/seed{seed}/eval_test.json").read_text())
        assert report["images"] == 1 and report["weights"] == "best.onnx"
    import csv

    summary = list(csv.DictReader((runs / "experiment/summary.csv").open()))
    assert len(summary) == 2 and all(
        r["train_real"] == "0" and r["train_synthetic"] == "1" for r in summary
    )


def test_changed_domain_hash_fails_before_importing_training_framework(
    tmp_path, sources, monkeypatch
):
    import sys

    real, split, synthetic = sources
    cfg = config(tmp_path, extra_domains={"synthetic": str(synthetic)}, imgsz=64)
    manifest = json.loads((synthetic / "manifest.json").read_text())
    (synthetic / manifest["samples"][0]["image"]).write_bytes(b"changed")

    class ForbiddenImport:
        def __getattr__(self, name):
            raise AssertionError("training framework imported before input checks")

    monkeypatch.setitem(sys.modules, "ultralytics", ForbiddenImport())
    with pytest.raises(ValueError, match="hash changed"):
        train.run(cfg, real, tmp_path / "runs", split)


@pytest.mark.parametrize("fraction", [False, True, None, [], "0.25"])
def test_training_fraction_rejects_non_numeric_values_before_preparation(tmp_path, fraction):
    path = config(tmp_path, train_fraction=fraction, extra_domains={"synthetic": "source"})
    with pytest.raises(ValueError, match="train_fraction"):
        train.load_config(path)
