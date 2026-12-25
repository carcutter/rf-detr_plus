# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Build the dataset-viewer manifest from the CSV index.

Reads ``data/index.csv`` (produced by ``build_dataset_csv.py``), joins each image
to its COCO bounding boxes (parsed once per ``_annotations.coco.json``), and
writes ``tools/viewer/manifest.json`` — the static input consumed by
``tools/viewer/index.html``.

Image paths in the manifest are stored relative to the repo root (e.g.
``data/processed/.../x.jpg``) so they resolve as ``/<path>`` when served by
``tools/serve.py`` from the repo root.

Example:
    uv run python tools/viewer/build_viewer_manifest.py
    uv run python tools/viewer/build_viewer_manifest.py --datasets license_plate --limit 500
"""

import argparse
import csv
import datetime
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _boxes_by_filename(label_path: Path) -> tuple[dict[str, list[list[float]]], dict[int, str]]:
    """Parse a COCO annotation file into per-image boxes and a category map.

    Args:
        label_path: Path to an ``_annotations.coco.json``.

    Returns:
        A tuple ``(boxes, categories)`` where ``boxes`` maps each image
        ``file_name`` to a list of ``[x, y, w, h, category_id]`` and
        ``categories`` maps ``category_id`` to its name.
    """
    coco = json.loads(label_path.read_text())
    id_to_name = {cat["id"]: cat["name"] for cat in coco["categories"]}
    id_to_fname = {img["id"]: img["file_name"] for img in coco["images"]}

    boxes: dict[str, list[list[float]]] = defaultdict(list)
    for ann in coco["annotations"]:
        fname = id_to_fname.get(ann["image_id"])
        if fname is None:
            continue
        x, y, w, h = ann["bbox"]
        boxes[fname].append([round(x, 1), round(y, 1), round(w, 1), round(h, 1), ann["category_id"]])
    return boxes, id_to_name


def build_manifest(
    csv_path: Path,
    data_root: str,
    datasets: list[str] | None,
    splits: list[str] | None,
    limit: int,
    seed: int,
) -> dict[str, object]:
    """Build the viewer manifest dict from the CSV index.

    Args:
        csv_path: Path to ``data/index.csv``.
        data_root: Data root the CSV paths are relative to (stored in the manifest).
        datasets: Optional allow-list of source datasets.
        splits: Optional allow-list of splits.
        limit: Max samples to emit (``0`` = all); a deterministic shuffle is
            applied before truncating so every dataset is represented.
        seed: RNG seed for the shuffle.

    Returns:
        The manifest dict ready to serialize.
    """
    with open(csv_path, newline="") as f:
        rows = [
            row
            for row in csv.DictReader(f)
            if (not datasets or row["dataset"] in datasets) and (not splits or row["split"] in splits)
        ]

    if limit and len(rows) > limit:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(rows))[:limit]
        rows = [rows[i] for i in sorted(idx.tolist())]

    # Parse each COCO file once and cache its box map.
    box_cache: dict[str, dict[str, list[list[float]]]] = {}
    categories: dict[int, str] = {}
    for label_rel in {row["label_path"] for row in rows}:
        boxes, cats = _boxes_by_filename(Path(data_root) / label_rel)
        box_cache[label_rel] = boxes
        categories.update(cats)

    samples = []
    for row in rows:
        fname = os.path.basename(row["image_path"])
        boxes = box_cache[row["label_path"]].get(fname, [])
        stem = os.path.splitext(fname)[0]
        samples.append(
            {
                "id": f"{row['dataset']}/{stem}",
                "image": f"{data_root}/{row['image_path']}",
                "dataset": row["dataset"],
                "split": row["split"],
                "image_size": [int(row["width"]) if row["width"] else 0, int(row["height"]) if row["height"] else 0],
                "n_boxes": len(boxes),
                "boxes": boxes,
            }
        )

    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "data_root": data_root,
        "categories": {str(k): v for k, v in sorted(categories.items())},
        "samples": samples,
    }


def main() -> None:
    """Parse CLI arguments and write the viewer manifest."""
    parser = argparse.ArgumentParser(description="Build the dataset-viewer manifest from the CSV index.")
    parser.add_argument("--csv", type=Path, default=Path("data/index.csv"), help="Input CSV index.")
    parser.add_argument("--out", type=Path, default=Path("tools/viewer/manifest.json"), help="Output manifest path.")
    parser.add_argument("--data_root", type=str, default="data", help="Data root the CSV paths are relative to.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Limit to these source datasets.")
    parser.add_argument("--splits", nargs="+", default=None, help="Limit to these splits.")
    parser.add_argument("--limit", type=int, default=3000, help="Max samples (0 = all). Default 3000.")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed used when --limit truncates.")
    args = parser.parse_args()

    manifest = build_manifest(args.csv, args.data_root, args.datasets, args.splits, args.limit, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest))
    print(f"Wrote {len(manifest['samples'])} samples to {args.out} ({len(manifest['categories'])} categories)")


if __name__ == "__main__":
    main()
