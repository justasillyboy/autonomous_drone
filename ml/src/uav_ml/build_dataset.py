"""uav-ml-build: lay out a YOLO-seg training folder from the frozen split.

    uv run uav-ml-build --dataset <unzipped dataset-real-286> \
        --split ml/configs/splits/real-286.json --out data/real-286 [--train-fraction 0.5]

Writes images/{train,val,test}, labels/{train,val,test} (hard links when possible) and a
data.yaml with the class names. --train-fraction keeps a contiguous-block subset of the
training frames for the label-budget experiment E1 (25 / 50 / 100 %), always the same frames
for a given fraction so runs are comparable.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

import yaml

from uav_ml.splits import SUBSETS, load_split, resolve, verify

CLASS_NAMES = ("circle", "semicircle", "H_landing")


def _place(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:  # another filesystem
        shutil.copy2(src, dst)


def subsample(pairs: list[tuple[Path, Path]], fraction: float) -> list[tuple[Path, Path]]:
    """Every k-th frame in time order, so the subset still spans the whole recording."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    keep = max(1, round(len(pairs) * fraction))
    step = len(pairs) / keep
    return [pairs[int(i * step)] for i in range(keep)]


def _place_label(src: Path, dst: Path) -> int:
    """Match read_label_file's polygon-only policy without editing frozen source labels.

    A few Roboflow files mix polygon masks with tiny box-only rows. New Ultralytics
    versions reject the entire image for that mixture; our evaluator already skips
    rows with fewer than three vertices. Record and omit only those rows in derived data.
    """
    rows = [line for line in src.read_text().splitlines() if line.strip()]
    polygons = [line for line in rows if len(line.split()) >= 7]
    omitted = len(rows) - len(polygons)
    if omitted:
        dst.parent.mkdir(parents=True, exist_ok=True)
        # An earlier build may have hard-linked this label to the frozen source.
        dst.unlink(missing_ok=True)
        dst.write_text("\n".join(polygons) + ("\n" if polygons else ""))
    else:
        _place(src, dst)
    return omitted


def build(dataset: Path, split_path: Path, out: Path, train_fraction: float = 1.0) -> dict:
    source = dataset.resolve()
    destinations = [
        out,
        *(out / kind / subset for kind in ("images", "labels") for subset in SUBSETS),
    ]
    for destination in destinations:
        resolved = destination.resolve()
        if resolved.is_relative_to(source) or source.is_relative_to(resolved):
            raise ValueError("output folders must be separate from the source dataset")
    split = load_split(split_path)
    problems = verify(split, dataset)
    if problems:
        raise ValueError("frozen split verification failed:\n" + "\n".join(problems))
    # Resolve every subset before changing any output, then synchronize the generated
    # folders. Otherwise rebuilding 100% -> 25% silently leaves the full label budget.
    selected = {subset: resolve(split, dataset, subset) for subset in SUBSETS}
    selected["train"] = subsample(selected["train"], train_fraction)
    counts = {}
    omitted = {}
    for subset in SUBSETS:
        pairs = selected[subset]
        for category, index in (("images", 0), ("labels", 1)):
            folder = out / category / subset
            folder.mkdir(parents=True, exist_ok=True)
            wanted = {pair[index].name for pair in pairs}
            for old in folder.iterdir():
                if old.is_file() and old.name not in wanted:
                    old.unlink()
        for img, label in pairs:
            _place(img, out / "images" / subset / img.name)
            n = _place_label(label, out / "labels" / subset / label.name)
            if n:
                omitted.setdefault(subset, {})[label.name] = n
        counts[subset] = len(pairs)
    data = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (out / "label_policy.json").write_text(
        json.dumps(
            {
                "policy": "polygon rows only, matching uav_ml.labels.read_label_file",
                "omitted_non_polygon_rows": omitted,
            },
            indent=2,
        )
        + "\n"
    )
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="uav-ml-build", description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    args = parser.parse_args(argv)
    counts = build(args.dataset, args.split, args.out, args.train_fraction)
    print(f"{counts} -> {args.out / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
