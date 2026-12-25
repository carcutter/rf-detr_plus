# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Build a CSV index of the RF-DETR+ COCO detection dataset.

This scans an RF-DETR-style dataset directory (``train/``, ``valid/``, ``test/``
subdirs, each containing an ``_annotations.coco.json`` plus its images) and
writes ``data/index.csv``. The CSV is the source of truth consumed by the
dataset viewer (``tools/viewer``), the metrics report (``tools/report.py``), and
any tooling that needs a flat, per-image manifest.

Unlike a segmentation pipeline that pairs an image with a mask file, detection
labels live inside the per-split ``_annotations.coco.json``. The "label" column
therefore points at that JSON, and per-image box counts are precomputed so
downstream tools don't have to re-parse the (large) annotation files.

Example:
    uv run python build_dataset_csv.py --root data
    uv run python build_dataset_csv.py --root data --include license_plate
"""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

# Image-dir / split names to look for inside the dataset directory.
_DEFAULT_SPLITS = ("train", "valid", "test")
_COCO_ANN_NAME = "_annotations.coco.json"
_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# CSV columns written by this script.
_CSV_COLUMNS = ("image_path", "label_path", "dataset", "split", "n_boxes", "width", "height")


def _dataset_source(file_name: str) -> str:
    """Derive the source dataset name from an RF-DETR image filename.

    Filenames are prefixed with their source subdir followed by ``__`` (e.g.
    ``car_segmentation__...`` or ``license_plate__gold_data__...``). The source
    is the substring before the first ``__``.

    Args:
        file_name: The COCO ``file_name`` for an image.

    Returns:
        The source dataset name, or ``"unknown"`` if no prefix is present.
    """
    stem = os.path.basename(file_name)
    return stem.split("__", 1)[0] if "__" in stem else "unknown"


def _index_split(
    split_dir: Path,
    split: str,
    data_root: Path,
    include: str | None,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Index a single split directory into CSV rows.

    Args:
        split_dir: Directory containing ``_annotations.coco.json`` and images.
        split: Split name (``train`` / ``valid`` / ``test``).
        data_root: Data root that ``image_path`` / ``label_path`` are made
            relative to.
        include: Optional substring; only images whose source dataset contains
            it are indexed.

    Returns:
        A tuple of (rows, missing_per_dataset) where ``rows`` is the list of CSV
        row dicts and ``missing_per_dataset`` counts images whose file is absent
        on disk, keyed by source dataset.
    """
    ann_path = split_dir / _COCO_ANN_NAME
    with open(ann_path) as f:
        coco = json.load(f)

    boxes_per_image: dict[int, int] = defaultdict(int)
    for ann in coco["annotations"]:
        boxes_per_image[ann["image_id"]] += 1

    rel_label = os.path.relpath(ann_path, data_root)
    rows: list[dict[str, object]] = []
    missing: Counter[str] = Counter()

    for image in coco["images"]:
        source = _dataset_source(image["file_name"])
        if include and include not in source:
            continue

        image_path = split_dir / image["file_name"]
        if not image_path.exists():
            missing[source] += 1
            continue

        rows.append(
            {
                "image_path": os.path.relpath(image_path, data_root),
                "label_path": rel_label,
                "dataset": source,
                "split": split,
                "n_boxes": boxes_per_image.get(image["id"], 0),
                "width": image.get("width", ""),
                "height": image.get("height", ""),
            }
        )

    return rows, dict(missing)


def build_index(
    root: Path,
    dataset_dir: Path,
    splits: tuple[str, ...],
    include: str | None,
    out_csv: Path,
) -> list[dict[str, object]]:
    """Scan a dataset directory and write the CSV index.

    Args:
        root: Data root; ``image_path`` / ``label_path`` are stored relative to it.
        dataset_dir: RF-DETR dataset directory holding the split subdirs.
        splits: Split subdir names to scan.
        include: Optional source-dataset substring filter.
        out_csv: Destination CSV path.

    Returns:
        The list of indexed row dicts.
    """
    all_rows: list[dict[str, object]] = []
    per_dataset: Counter[str] = Counter()
    per_split: Counter[str] = Counter()
    missing_total: Counter[str] = Counter()

    for split in splits:
        split_dir = dataset_dir / split
        if not (split_dir / _COCO_ANN_NAME).exists():
            print(f"  [skip] {split}: no {_COCO_ANN_NAME} found")
            continue
        rows, missing = _index_split(split_dir, split, root, include)
        all_rows.extend(rows)
        per_split[split] += len(rows)
        for row in rows:
            per_dataset[str(row["dataset"])] += 1
        for source, count in missing.items():
            missing_total[source] += count

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nWrote {len(all_rows)} rows to {out_csv}")
    print("\nPer split:")
    for split in splits:
        if per_split.get(split):
            print(f"  {split:<8} {per_split[split]}")
    print("\nPer source dataset:")
    for source, count in sorted(per_dataset.items()):
        print(f"  {source:<24} {count}")
    if missing_total:
        print("\nMissing images on disk (NOT indexed):")
        for source, count in sorted(missing_total.items()):
            print(f"  {source:<24} {count}")
    else:
        print("\nNo missing images.")

    return all_rows


def main() -> None:
    """Parse CLI arguments and build the dataset index."""
    parser = argparse.ArgumentParser(description="Build a CSV index of the RF-DETR+ COCO detection dataset.")
    parser.add_argument("--root", type=Path, default=Path("data"), help="Data root (default: data).")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="processed/car_parts_det_rfdetr",
        help="Dataset dir with split subdirs, relative to --root (default: processed/car_parts_det_rfdetr).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(_DEFAULT_SPLITS),
        help="Split subdirs to scan (default: train valid test).",
    )
    parser.add_argument(
        "--include",
        type=str,
        default=None,
        help="Only index images whose source dataset contains this substring.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path (default: <root>/index.csv).",
    )
    args = parser.parse_args()

    root = args.root
    dataset_dir = root / args.dataset_dir
    out_csv = args.out if args.out is not None else root / "index.csv"

    if not dataset_dir.exists():
        parser.error(f"dataset dir not found: {dataset_dir}")

    build_index(root, dataset_dir, tuple(args.splits), args.include, out_csv)


if __name__ == "__main__":
    main()
