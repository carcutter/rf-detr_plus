# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Helpers for loading and splitting the CSV dataset index.

These functions back the reproducible 80/20 split used by the training entry
point and the tooling. The RF-DETR dataset already ships with ``train`` /
``valid`` / ``test`` directories, so directory-based training is the default;
these helpers exist for the case where a flat pool of images must be carved into
a reproducible train/val split (e.g. evaluating on a re-split of one source
dataset). ``data/index.csv`` is produced by ``build_dataset_csv.py``.
"""

import csv as _csv
import os

import numpy as np

# Path columns that should be resolved against the data root when loaded.
_PATH_COLUMNS = ("image_path", "label_path", "mask_path")


def _load_pair_list_from_csv(csv_path: str, data_root: str) -> list[dict[str, str]]:
    """Load index rows from a CSV, resolving relative paths against ``data_root``.

    Args:
        csv_path: Path to the CSV index (e.g. ``data/index.csv``).
        data_root: Root that relative path columns are joined against.

    Returns:
        A list of row dicts with path columns made absolute.
    """
    rows: list[dict[str, str]] = []
    with open(csv_path, newline="") as f:
        for row in _csv.DictReader(f):
            for col in _PATH_COLUMNS:
                value = row.get(col)
                if value and not os.path.isabs(value):
                    row[col] = os.path.join(data_root, value)
            rows.append(row)
    return rows


def _split_pairs(
    pairs: list[dict[str, str]],
    val_frac: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deterministically split a list of rows into train/val partitions.

    Uses ``numpy.random.default_rng(seed)`` so the same seed reproduces the same
    split across runs.

    Args:
        pairs: Rows to split (e.g. from :func:`_load_pair_list_from_csv`).
        val_frac: Fraction assigned to the validation partition.
        seed: RNG seed controlling the shuffle.

    Returns:
        A ``(train, val)`` tuple of row lists.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_val = int(round(len(pairs) * val_frac))
    val_set = set(idx[:n_val].tolist())
    train = [p for i, p in enumerate(pairs) if i not in val_set]
    val = [p for i, p in enumerate(pairs) if i in val_set]
    return train, val
