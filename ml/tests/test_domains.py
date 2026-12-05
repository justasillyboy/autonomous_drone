"""E1 mixtures preserve frozen partitions, provenance and source files."""

import json
import os

import cv2
import numpy as np
import pytest
import yaml
from uav_ml import domains
from uav_ml.splits import make_split, sha256
from uav_ml.synth import write_dataset

POLYGON = "0 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n"


@pytest.fixture
def real(tmp_path):
    root = tmp_path / "real"
    (root / "session/images").mkdir(parents=True)
    (root / "session/labels").mkdir()
    for frame in [0, 2, 4, 6, 36, 45]:
        image = np.full((12, 16, 3), frame + 10, dtype=np.uint8)
        stem = f"real_frame_{frame:04d}"
        assert cv2.imwrite(str(root / f"session/images/{stem}.png"), image)
        (root / f"session/labels/{stem}.txt").write_text(POLYGON)
    split = tmp_path / "split.json"
    split.write_text(json.dumps(make_split(root)))
    return root, split


def _extra(root, values=(150,), stems=None):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    samples = []
    for index, value in enumerate(values):
        stem = stems[index] if stems else f"frame_{index}"
        image = root / f"images/{stem}.png"
        label = root / f"labels/{stem}.txt"
        assert cv2.imwrite(str(image), np.full((12, 16, 3), value, dtype=np.uint8))
        label.write_text(POLYGON)
        samples.append(
            {
                "image": str(image.relative_to(root)),
                "label": str(label.relative_to(root)),
                "image_sha256": sha256(image),
                "label_sha256": sha256(label),
            }
        )
    manifest = {"class_names": ["circle", "semicircle", "H_landing"], "samples": samples}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def _snapshot(root):
    return {
        str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }


def _edit_manifest(root, change):
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_text(json.dumps(manifest))


def test_synthetic_only_retains_frozen_real_evaluation_and_source_provenance(tmp_path, real):
    root, split = real
    synthetic = tmp_path / "synthetic"
    write_dataset(synthetic, 1, first_seed=12)
    out = tmp_path / "mixture"
    counts = domains.build_domains(root, split, out, 0, {"synthetic": synthetic})
    assert counts == {
        "train": 1,
        "val": 1,
        "test": 1,
        "train_by_domain": {"real": 0, "synthetic": 1, "gazebo": 0},
    }
    assert {path.name for path in (out / "images/train").iterdir()} == {
        "synthetic_synthetic_12.png"
    }
    assert [path.name for path in (out / "images/val").iterdir()] == ["real_frame_0036.png"]
    assert [path.name for path in (out / "images/test").iterdir()] == ["real_frame_0045.png"]
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["path"] == str(out.resolve())
    assert data["names"] == {0: "circle", 1: "semicircle", 2: "H_landing"}
    manifest = json.loads((out / "domain_manifest.json").read_text())
    assert manifest["builder"] == "uav_ml.domains" and manifest["version"] == 1
    assert manifest["counts"] == counts
    assert manifest["sources"]["real"]["split_sha256"] == sha256(split)
    assert manifest["sources"]["synthetic"]["manifest_sha256"] == sha256(
        synthetic / "manifest.json"
    )
    samples = manifest["samples"]
    assert [(item["domain"], item["subset"]) for item in samples] == [
        ("synthetic", "train"),
        ("real", "val"),
        ("real", "test"),
    ]
    for sample in samples:
        source = root if sample["domain"] == "real" else synthetic
        assert sample["image_sha256"] == sha256(source / sample["source_image"])
        assert sample["label_sha256"] == sha256(source / sample["source_label"])
        assert (out / sample["image"]).is_file() and (out / sample["label"]).is_file()


def test_mixed_budget_matches_existing_subsample_and_prefixes_domains(tmp_path, real):
    root, split = real
    synthetic = _extra(tmp_path / "synthetic", (150, 151))
    gazebo = _extra(tmp_path / "gazebo", (160,))
    out = tmp_path / "mixture"
    counts = domains.build_domains(
        root, split, out, 0.5, {"gazebo": gazebo, "synthetic": synthetic}
    )
    assert counts == {
        "train": 5,
        "val": 1,
        "test": 1,
        "train_by_domain": {"real": 2, "synthetic": 2, "gazebo": 1},
    }
    assert {path.stem for path in (out / "labels/train").iterdir()} == {
        "real_frame_0000",
        "real_frame_0004",
        "synthetic_frame_0",
        "synthetic_frame_1",
        "gazebo_frame_0",
    }


def test_exact_rebuild_removes_obsolete_membership_and_preserves_unrelated_files(tmp_path, real):
    root, split = real
    extra = _extra(tmp_path / "synthetic", (150, 151))
    out = tmp_path / "mixture"
    domains.build_domains(root, split, out, 1, {"synthetic": extra})
    (out / "notes.txt").write_text("retain this")
    (out / "images/readme.txt").write_text("also retain this")
    (out / "labels/train/obsolete/nested").mkdir(parents=True)
    (out / "labels/train/obsolete/nested/file.txt").write_text("stale")
    before_source = _snapshot(root), _snapshot(extra)
    counts = domains.build_domains(root, split, out, 0.25)
    assert counts["train"] == 1
    assert [path.name for path in (out / "images/train").iterdir()] == ["real_frame_0000.png"]
    assert [path.name for path in (out / "labels/train").iterdir()] == ["real_frame_0000.txt"]
    assert (out / "notes.txt").read_text() == "retain this"
    assert (out / "images/readme.txt").read_text() == "also retain this"
    assert (_snapshot(root), _snapshot(extra)) == before_source


@pytest.mark.parametrize("kind", ["real_image", "real_label", "extra_image", "extra_label"])
def test_changed_inputs_fail_before_modifying_managed_output(tmp_path, real, kind):
    root, split = real
    extra = _extra(tmp_path / "synthetic")
    out = tmp_path / "mixture"
    domains.build_domains(root, split, out, 0.5, {"synthetic": extra})
    location, relative = {
        "real_image": (root, "session/images/real_frame_0045.png"),
        "real_label": (root, "session/labels/real_frame_0045.txt"),
        "extra_image": (extra, "images/frame_0.png"),
        "extra_label": (extra, "labels/frame_0.txt"),
    }[kind]
    source = location / relative
    # Replace the inode to avoid changing a legitimately hard-linked derived file.
    data = source.read_bytes()
    source.unlink()
    source.write_bytes(data + b"changed")
    before = _snapshot(out)
    with pytest.raises(ValueError, match=r"changed|hash"):
        domains.build_domains(root, split, out, 0, {"synthetic": extra})
    assert _snapshot(out) == before


@pytest.mark.parametrize("missing", ["image", "label", "manifest"])
def test_missing_extra_inputs_do_not_create_output(tmp_path, real, missing):
    root, split = real
    extra = _extra(tmp_path / "synthetic")
    path = {
        "image": "images/frame_0.png",
        "label": "labels/frame_0.txt",
        "manifest": "manifest.json",
    }[missing]
    (extra / path).unlink()
    out = tmp_path / "mixture"
    with pytest.raises((ValueError, FileNotFoundError)):
        domains.build_domains(root, split, out, 0, {"synthetic": extra})
    assert not out.exists()


@pytest.mark.parametrize("value", [46, 55])
def test_extra_holdout_content_is_rejected_even_with_different_filename(tmp_path, real, value):
    root, split = real
    extra = _extra(tmp_path / "synthetic", (value,))
    out = tmp_path / "mixture"
    with pytest.raises(ValueError, match=r"validation|holdout|evaluation"):
        domains.build_domains(root, split, out, 0, {"synthetic": extra})
    assert not out.exists()


@pytest.mark.parametrize("cross_domain", [False, True])
def test_duplicate_extra_content_is_rejected(tmp_path, real, cross_domain):
    root, split = real
    first = _extra(tmp_path / "synthetic", (150,) if cross_domain else (150, 150))
    extras = {"synthetic": first}
    if cross_domain:
        extras["gazebo"] = _extra(tmp_path / "gazebo", (150,))
    with pytest.raises(ValueError, match="duplicate"):
        domains.build_domains(root, split, tmp_path / "mixture", 0, extras)
    assert not (tmp_path / "mixture").exists()


def test_extra_content_cannot_duplicate_selected_real_training_frame(tmp_path, real):
    root, split = real
    extra = _extra(tmp_path / "synthetic", (10,))
    with pytest.raises(ValueError, match="duplicate"):
        domains.build_domains(root, split, tmp_path / "mixture", 1, {"synthetic": extra})


@pytest.mark.parametrize(
    "invalid", ["classes", "samples", "hash", "duplicate_stem", "absolute", "traversal", "mismatch"]
)
def test_invalid_manifests_fail_before_writing(tmp_path, real, invalid):
    root, split = real
    extra = _extra(tmp_path / "synthetic", (150, 151))

    def change(manifest):
        sample = manifest["samples"][0]
        if invalid == "classes":
            manifest["class_names"] = ["H_landing", "circle", "semicircle"]
        elif invalid == "samples":
            manifest["samples"] = {}
        elif invalid == "hash":
            sample.pop("image_sha256")
        elif invalid == "duplicate_stem":
            manifest["samples"].append(dict(sample))
        elif invalid == "absolute":
            sample["image"] = str((extra / sample["image"]).resolve())
        elif invalid == "traversal":
            sample["image"] = "../real/session/images/real_frame_0000.png"
        else:
            sample["label"] = "labels/frame_1.txt"

    _edit_manifest(extra, change)
    out = tmp_path / "mixture"
    with pytest.raises(ValueError):
        domains.build_domains(root, split, out, 0, {"synthetic": extra})
    assert not out.exists()


def test_extra_source_symlink_cannot_escape_its_manifest_root(tmp_path, real):
    root, split = real
    extra = _extra(tmp_path / "synthetic")
    image = extra / "images/frame_0.png"
    image.unlink()
    image.symlink_to(root / "session/images/real_frame_0000.png")
    with pytest.raises(ValueError, match=r"outside|escape|relative"):
        domains.build_domains(root, split, tmp_path / "mixture", 0, {"synthetic": extra})


@pytest.mark.parametrize(
    "alias", ["inside_real", "contains_real", "same_extra", "subset_symlink", "output_symlink"]
)
def test_output_cannot_alias_or_contain_sources(tmp_path, real, alias):
    root, split = real
    extra = _extra(tmp_path / "synthetic")
    out = tmp_path / "mixture"
    if alias == "inside_real":
        out = root / "derived"
    elif alias == "contains_real":
        out = tmp_path
    elif alias == "same_extra":
        out = extra
    elif alias == "subset_symlink":
        (out / "images").mkdir(parents=True)
        (out / "images/train").symlink_to(extra / "images", target_is_directory=True)
    else:
        out.symlink_to(extra, target_is_directory=True)
    before = _snapshot(root), _snapshot(extra)
    with pytest.raises(ValueError, match=r"source|symlink"):
        domains.build_domains(root, split, out, 0, {"synthetic": extra})
    assert (_snapshot(root), _snapshot(extra)) == before


@pytest.mark.parametrize("marker", [None, {}, {"builder": "other", "version": 1}])
def test_unmanaged_nonempty_output_is_not_deleted(tmp_path, real, marker):
    root, split = real
    out = tmp_path / "mixture"
    out.mkdir()
    (out / "keep.txt").write_text("keep")
    if marker is not None:
        (out / "domain_manifest.json").write_text(json.dumps(marker))
    before = _snapshot(out)
    with pytest.raises(ValueError, match="managed"):
        domains.build_domains(root, split, out)
    assert _snapshot(out) == before


def test_polygon_filter_never_modifies_hardlinked_source_labels(tmp_path, real):
    root, split = real
    label = root / "session/labels/real_frame_0036.txt"
    label.write_text(POLYGON + "0 0.5 0.5 0.1 0.1\n")
    split.write_text(json.dumps(make_split(root)))
    out = tmp_path / "mixture"
    domains.build_domains(root, split, out)
    derived = out / "labels/val" / label.name
    derived.unlink()
    os.link(label, derived)
    original = label.read_bytes()
    domains.build_domains(root, split, out)
    assert label.read_bytes() == original
    assert derived.read_text() == POLYGON
    policy = json.loads((out / "label_policy.json").read_text())
    assert policy["omitted_non_polygon_rows"] == {"val": {label.name: 1}}


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_fraction_does_not_create_output(tmp_path, real, fraction):
    root, split = real
    out = tmp_path / "mixture"
    with pytest.raises(ValueError, match="fraction"):
        domains.build_domains(root, split, out, fraction)
    assert not out.exists()


@pytest.mark.parametrize("empty", ["none", "empty_manifest", "unknown_domain"])
def test_empty_training_set_or_unknown_domain_is_rejected(tmp_path, real, empty):
    root, split = real
    extras = None
    if empty == "empty_manifest":
        extra = _extra(tmp_path / "synthetic", ())
        extras = {"synthetic": extra}
    elif empty == "unknown_domain":
        extras = {"real": _extra(tmp_path / "wrong")}
    with pytest.raises(ValueError):
        domains.build_domains(root, split, tmp_path / "mixture", 0, extras)
