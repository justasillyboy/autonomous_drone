"""Assemble hash-checked E1 training domains around frozen real evaluation splits."""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import yaml

from uav_ml.build_dataset import CLASS_NAMES, _place, _place_label, subsample
from uav_ml.splits import SUBSETS, labelled_images, load_split, resolve, sha256, verify

_EXTRA_DOMAINS = ("synthetic", "gazebo")
_ARTIFACTS = ("data.yaml", "label_policy.json", "domain_manifest.json")


@dataclass(frozen=True)
class _Sample:
    domain: str
    subset: str
    root: Path
    image: Path
    label: Path
    image_sha256: str
    label_sha256: str

    @property
    def stem(self) -> str:
        prefix = "" if self.domain == "real" else f"{self.domain}_"
        return prefix + self.image.stem

    @property
    def image_name(self) -> str:
        return self.stem + self.image.suffix


def _source_file(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError("manifest file paths must be nonempty relative strings")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"manifest path must be relative without traversal: {relative}")
    source = root / path
    if not source.resolve().is_relative_to(root):
        raise ValueError(f"source path escapes outside its root: {relative}")
    if not source.is_file():
        raise ValueError(f"source file missing: {source}")
    return source


def _extra_samples(domain: str, root: Path) -> tuple[list[_Sample], dict]:
    manifest_path = _source_file(root, "manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"invalid {domain} manifest: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("class_names") != list(CLASS_NAMES):
        raise ValueError(f"{domain} manifest class_names must be {list(CLASS_NAMES)}")
    if not isinstance(manifest.get("samples"), list):
        raise ValueError(f"{domain} manifest samples must be a list")
    samples = []
    for entry in manifest["samples"]:
        if not isinstance(entry, dict):
            raise ValueError(f"{domain} manifest samples must be objects")
        image = _source_file(root, entry.get("image"))
        label = _source_file(root, entry.get("label"))
        if image.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
            raise ValueError(f"unsupported source image extension: {image}")
        if label.suffix.lower() != ".txt" or label.stem != image.stem:
            raise ValueError(f"image and label must have matching stems: {image}, {label}")
        hashes = {}
        for key, path in (("image_sha256", image), ("label_sha256", label)):
            expected = entry.get(key)
            if not isinstance(expected, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
                raise ValueError(f"{domain} manifest requires a SHA256 hash for {key}")
            actual = sha256(path)
            if actual != expected.lower():
                raise ValueError(f"{domain} source hash changed: {path}")
            hashes[key] = actual
        samples.append(_Sample(domain, "train", root, image, label, **hashes))
    return samples, {"root": str(root), "manifest_sha256": sha256(manifest_path)}


def _real_samples(root: Path, split_path: Path, fraction: float) -> dict[str, list[_Sample]]:
    split = load_split(split_path)
    if not isinstance(split, dict) or not isinstance(split.get("subsets"), dict):
        raise ValueError("frozen split must contain subsets")
    if any(not isinstance(split["subsets"].get(subset), list) for subset in SUBSETS):
        raise ValueError("frozen split must contain train, val and test lists")
    names = [image.name for image, _ in labelled_images(root)]
    if len(names) != len(set(names)):
        raise ValueError("real source has duplicate image filenames")
    problems = verify(split, root)
    if problems:
        raise ValueError("frozen split verification failed:\n" + "\n".join(problems))
    selected = {}
    for subset in SUBSETS:
        pairs = resolve(split, root, subset)
        if subset == "train":
            pairs = subsample(pairs, fraction) if fraction and pairs else []
        samples = []
        for image, label in pairs:
            for path in (image, label):
                if not path.resolve().is_relative_to(root):
                    raise ValueError(f"real source path escapes outside its root: {path}")
            samples.append(
                _Sample("real", subset, root, image, label, sha256(image), sha256(label))
            )
        selected[subset] = samples
    return selected


def _output_preflight(out: Path, sources: list[Path]) -> None:
    folders = [out / kind / subset for kind in ("images", "labels") for subset in SUBSETS]
    locations = [
        out,
        out / "images",
        out / "labels",
        *folders,
        *(out / name for name in _ARTIFACTS),
    ]
    for destination in locations:
        resolved = destination.resolve()
        if any(
            resolved.is_relative_to(source) or source.is_relative_to(resolved) for source in sources
        ):
            raise ValueError("output paths must be separate from source files and directories")
        if destination.is_symlink():
            raise ValueError(f"generated output paths cannot be symlinks: {destination}")
    for folder in [out, out / "images", out / "labels", *folders]:
        if folder.exists() and not folder.is_dir():
            raise ValueError(f"generated output folder is not a directory: {folder}")
    for folder in folders:
        if folder.is_dir() and any(path.is_symlink() for path in folder.rglob("*")):
            raise ValueError(f"generated subset cannot contain symlinks: {folder}")
    for name in _ARTIFACTS:
        artifact = out / name
        if artifact.exists() and not artifact.is_file():
            raise ValueError(f"generated artifact is not a file: {artifact}")
    if out.exists() and any(out.iterdir()):
        try:
            marker = json.loads((out / "domain_manifest.json").read_text())
        except (OSError, ValueError, UnicodeError) as error:
            raise ValueError("nonempty output is not a managed uav_ml.domains dataset") from error
        if (
            not isinstance(marker, dict)
            or marker.get("builder") != "uav_ml.domains"
            or marker.get("version") != 1
            or marker.get("output_root") != str(out.resolve())
            or not isinstance(marker.get("samples"), list)
            or not isinstance(marker.get("counts"), dict)
        ):
            raise ValueError("nonempty output is not a managed uav_ml.domains dataset")


def _json_file(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def build_domains(
    real_dataset: Path,
    split_path: Path,
    out: Path,
    train_fraction: float = 1.0,
    extra_domains: Mapping[str, Path] | None = None,
) -> dict:
    """Build an E1 mixture; only frozen real frames enter validation and test.

    All sources are verified before changing output. Extra domains are selected in
    full, and zero real training labels requires at least one extra training image.
    Nonempty output is rebuildable only with this builder's ownership manifest.
    Generated subset directories are replaced exactly; unrelated files elsewhere
    are retained. Source and output paths must be separate, without output symlinks.
    """
    if (
        isinstance(train_fraction, bool)
        or not isinstance(train_fraction, Real)
        or not math.isfinite(train_fraction)
        or not 0 <= train_fraction <= 1
    ):
        raise ValueError("train_fraction must be a finite number in [0, 1]")
    train_fraction = float(train_fraction)
    if extra_domains is not None and not isinstance(extra_domains, Mapping):
        raise ValueError("extra_domains must map synthetic/gazebo to source roots")
    extras = extra_domains or {}
    if set(extras) - set(_EXTRA_DOMAINS):
        raise ValueError("extra domain keys must be synthetic or gazebo")
    root, split_path, out = Path(real_dataset).resolve(), Path(split_path).resolve(), Path(out)
    roots = {
        domain: Path(extras[domain]).resolve() for domain in _EXTRA_DOMAINS if domain in extras
    }
    # Check aliases before reading managed markers or synchronizing directories.
    _output_preflight(out, [root, split_path, *roots.values()])
    selected = _real_samples(root, split_path, train_fraction)
    sources = {
        "real": {
            "root": str(root),
            "split_path": str(split_path),
            "split_sha256": sha256(split_path),
        }
    }
    heldout_hashes = {
        sample.image_sha256 for subset in ("val", "test") for sample in selected[subset]
    }
    training_hashes = {sample.image_sha256 for sample in selected["train"]}
    for domain, source_root in roots.items():
        samples, provenance = _extra_samples(domain, source_root)
        sources[domain] = provenance
        for sample in samples:
            if sample.image_sha256 in heldout_hashes:
                raise ValueError(
                    f"{domain} image leaks frozen holdout evaluation content: {sample.image}"
                )
            if sample.image_sha256 in training_hashes:
                raise ValueError(f"duplicate training image content: {sample.image}")
            training_hashes.add(sample.image_sha256)
        selected["train"].extend(samples)
    if not selected["train"]:
        raise ValueError(
            "training set is empty; zero real fraction requires nonempty extra domains"
        )
    for subset, samples in selected.items():
        stems = [sample.stem.casefold() for sample in samples]
        if len(stems) != len(set(stems)):
            raise ValueError(f"duplicate output stems in {subset}")
    train_by_domain = {
        domain: sum(sample.domain == domain for sample in selected["train"])
        for domain in ("real", *_EXTRA_DOMAINS)
    }
    counts = {subset: len(selected[subset]) for subset in SUBSETS}
    counts["train_by_domain"] = train_by_domain
    manifest = {
        "builder": "uav_ml.domains",
        "version": 1,
        "output_root": str(out.resolve()),
        "class_names": list(CLASS_NAMES),
        "train_fraction": train_fraction,
        "counts": counts,
        "sources": sources,
        "samples": [],
    }
    # Stage first, including label filtering, so preparation errors leave output intact.
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".uav-domains-", dir=out.parent) as temporary:
        stage = Path(temporary)
        omitted = {}
        for subset, samples in selected.items():
            for kind in ("images", "labels"):
                (stage / kind / subset).mkdir(parents=True)
            for sample in samples:
                image_name = f"images/{subset}/{sample.image_name}"
                label_name = f"labels/{subset}/{sample.stem}.txt"
                _place(sample.image, stage / image_name)
                filtered = _place_label(sample.label, stage / label_name)
                if filtered:
                    omitted.setdefault(subset, {})[f"{sample.stem}.txt"] = filtered
                manifest["samples"].append(
                    {
                        "domain": sample.domain,
                        "subset": subset,
                        "source_image": str(sample.image.relative_to(sample.root)),
                        "source_label": str(sample.label.relative_to(sample.root)),
                        "image_sha256": sample.image_sha256,
                        "label_sha256": sample.label_sha256,
                        "image": image_name,
                        "label": label_name,
                        "derived_label_sha256": sha256(stage / label_name),
                    }
                )
        data = {
            "path": str(out.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": dict(enumerate(CLASS_NAMES)),
        }
        (stage / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
        _json_file(
            stage / "label_policy.json",
            {
                "policy": "polygon rows only, matching uav_ml.labels.read_label_file",
                "omitted_non_polygon_rows": omitted,
            },
        )
        _json_file(stage / "domain_manifest.json", manifest)
        out.mkdir(parents=True, exist_ok=True)
        for kind in ("images", "labels"):
            (out / kind).mkdir(exist_ok=True)
            for subset in SUBSETS:
                destination = out / kind / subset
                if destination.exists():
                    shutil.rmtree(destination)
                (stage / kind / subset).replace(destination)
        for name in _ARTIFACTS:
            (stage / name).replace(out / name)
    return counts
