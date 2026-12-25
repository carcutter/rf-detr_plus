# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Fine-tuning entry point for RF-DETR+ (XLarge / 2XLarge) on a COCO dataset.

This is a thin wrapper around the base ``rfdetr`` training stack. All training,
the validation loop, checkpointing, and experiment logging are provided by
``rfdetr`` via PyTorch Lightning; this script only:

* selects the RF-DETR+ model variant,
* maps ``--logger {tensorboard,wandb,both}`` onto rfdetr's native logger flags,
* exposes a fast ``--smoke_test N`` path (tiny subset, low resolution, from
  scratch) for validating the pipeline end-to-end, and
* prints a one-line ``SUMMARY:`` of the final epoch's losses and detection
  metrics (parsed from the run's ``metrics.csv``).

Detection metrics (``val/mAP_50``, ``val/mAP_50_95``, ``val/F1``) are computed
and logged by rfdetr's ``COCOEvalCallback`` — there is no segmentation
``Contour mIoU`` here because RF-DETR+ XLarge / 2XLarge are bounding-box models.

Example:
    uv run --group train python train.py --model xlarge --epochs 50 --logger both
    uv run --group train python train.py --smoke_test 3 --epochs 1
"""

import argparse
import csv
import datetime
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rfdetr_plus import RFDETR2XLarge, RFDETRXLarge
from tools.cli_config import add_config_arg, dump_resolved_config, parse_args_with_yaml

# Model variant registry: CLI name -> (class, patch_size * num_windows).
# The product is the resolution divisor each variant requires.
_MODELS = {
    "xlarge": (RFDETRXLarge, 20),
    "2xlarge": (RFDETR2XLarge, 40),
}

# Metrics surfaced in the SUMMARY line, mapped from their metrics.csv column.
_SUMMARY_METRICS = {
    "train_loss": "train/loss",
    "val_loss": "val/loss",
    "mAP_50": "val/mAP_50",
    "mAP_50_95": "val/mAP_50_95",
    "F1": "val/F1",
}


def build_parser() -> argparse.ArgumentParser:
    """Construct the training CLI parser.

    Returns:
        The configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(description="Fine-tune an RF-DETR+ model on a COCO detection dataset.")
    add_config_arg(parser)
    parser.add_argument("--model", choices=sorted(_MODELS), default="xlarge", help="Model variant (default: xlarge).")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="data/processed/car_parts_det_rfdetr",
        help="RF-DETR dataset dir (train/valid/test with _annotations.coco.json).",
    )
    parser.add_argument("--output_dir", type=str, default="runs", help="Parent dir for run folders (default: runs).")
    parser.add_argument("--run", type=str, default=None, help="Run name; defaults to <timestamp>-<model>.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=4, help="Per-device batch size.")
    parser.add_argument("--grad_accum_steps", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Base learning rate.")
    parser.add_argument("--lr_encoder", type=float, default=1.5e-4, help="Encoder learning rate.")
    parser.add_argument("--num_workers", type=int, default=2, help="Dataloader workers.")
    parser.add_argument(
        "--pin_memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pin host memory for faster H2D copies (train + val loaders).",
    )
    parser.add_argument(
        "--persistent_workers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep dataloader workers alive across epochs (train + val loaders).",
    )
    parser.add_argument("--resolution", type=int, default=None, help="Override input resolution (must divide cleanly).")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g. cuda, cuda:0, cpu).")
    parser.add_argument(
        "--logger",
        choices=("tensorboard", "wandb", "both"),
        default="both",
        help="Experiment-logging backend(s) (default: both).",
    )
    parser.add_argument("--project", type=str, default="rfdetr-plus", help="W&B project name.")
    parser.add_argument("--wandb_entity", type=str, default=None, help="W&B entity (team/org), e.g. meero_rd.")
    parser.add_argument("--resume", type=str, default=None, help="Path to a .ckpt to resume training from.")
    parser.add_argument("--checkpoint_interval", type=int, default=10, help="Epochs between archive checkpoints.")
    parser.add_argument(
        "--log_images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Log augmented-input and val GT/prediction image overlays to W&B (default on).",
    )
    parser.add_argument("--log_images_count", type=int, default=8, help="Images per W&B overlay panel.")
    # Reproducible-split flags (see build_dataset_csv.py / tools/dataset_index.py).
    # RF-DETR trains from the dataset's own train/valid/test dirs, so these govern
    # CSV-pool re-splitting and the deterministic --smoke_test subset sampler.
    parser.add_argument("--val_split", type=float, default=0.2, help="Val fraction for CSV-pool re-splitting.")
    parser.add_argument("--csv_split_seed", type=int, default=42, help="Seed for reproducible CSV/smoke sampling.")
    parser.add_argument(
        "--smoke_test",
        type=int,
        default=None,
        metavar="N",
        help="Fast pipeline check: cap each split to N batches and force a single short epoch.",
    )
    return parser


def load_class_names(dataset_dir: str) -> dict[int, str]:
    """Read the model's 0-based label index → class name map from a dataset split.

    RF-DETR's Roboflow/COCO loader remaps sparse ``category_id`` values to
    contiguous 0-based label indices via
    ``cat2label = {cat_id: i for i, cat_id in enumerate(sorted(category_ids))}``
    (see ``rfdetr.datasets.coco``). The model's ``targets["labels"]`` and its
    prediction indices therefore live in this 0-based space — NOT the raw
    ``category_id`` space. We must mirror that exact mapping, otherwise W&B box
    captions are shifted by the category-id offset (e.g. id 1 "car" → label 0).

    Args:
        dataset_dir: RF-DETR dataset dir with split subdirs.

    Returns:
        A ``{label_index: name}`` mapping aligned to the model's label space
        (empty if no annotation file is found).
    """
    for split in ("train", "valid", "test"):
        ann = Path(dataset_dir) / split / "_annotations.coco.json"
        if ann.exists():
            cats = sorted(json.loads(ann.read_text()).get("categories", []), key=lambda c: c["id"])
            return {i: c["name"] for i, c in enumerate(cats)}
    return {}


def resolve_logger_flags(logger: str) -> tuple[bool, bool]:
    """Map the ``--logger`` choice onto rfdetr's native logger booleans.

    Args:
        logger: One of ``"tensorboard"``, ``"wandb"``, ``"both"``.

    Returns:
        A ``(tensorboard, wandb)`` tuple of booleans.
    """
    return logger in ("tensorboard", "both"), logger in ("wandb", "both")


def build_smoke_subset(dataset_dir: Path, out_dir: Path, n_images: int, seed: int) -> Path:
    """Build a tiny COCO subset for the smoke test.

    Samples up to ``n_images`` images (deterministically, via ``seed``) from each
    available split of ``dataset_dir``, symlinks them into ``out_dir``, and writes
    a filtered ``_annotations.coco.json`` per split. All categories are preserved
    so num-classes auto-detection still aligns to the real taxonomy.

    Args:
        dataset_dir: Source RF-DETR dataset directory.
        out_dir: Destination directory for the subset (recreated if present).
        n_images: Max images to keep per split.
        seed: RNG seed for reproducible image sampling.

    Returns:
        The path to the created subset directory.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    rng = np.random.default_rng(seed)

    available = [s for s in ("train", "valid", "test") if (dataset_dir / s / "_annotations.coco.json").exists()]
    # RF-DETR requires train + valid; mirror the first available split if any is missing.
    for split in ("train", "valid", "test"):
        src_split = split if split in available else available[0]
        src_dir = dataset_dir / src_split
        coco = json.loads((src_dir / "_annotations.coco.json").read_text())

        images = coco["images"]
        idx = rng.permutation(len(images))[:n_images]
        kept = [images[i] for i in sorted(idx.tolist())]
        kept_ids = {im["id"] for im in kept}
        kept_anns = [a for a in coco["annotations"] if a["image_id"] in kept_ids]

        dst_dir = out_dir / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        for im in kept:
            src_img = (src_dir / im["file_name"]).resolve()
            (dst_dir / im["file_name"]).symlink_to(src_img)
        (dst_dir / "_annotations.coco.json").write_text(
            json.dumps({"images": kept, "annotations": kept_anns, "categories": coco["categories"]})
        )

    return out_dir


def summarize_metrics(output_dir: Path) -> str:
    """Read ``metrics.csv`` and build a one-line summary of final-epoch metrics.

    Args:
        output_dir: Run directory containing PTL's ``metrics.csv``.

    Returns:
        A ``SUMMARY:`` line with the last non-empty value of each tracked metric.
    """
    metrics_csv = output_dir / "metrics.csv"
    latest: dict[str, str] = {}
    if metrics_csv.exists():
        with open(metrics_csv, newline="") as f:
            for row in csv.DictReader(f):
                for key, column in _SUMMARY_METRICS.items():
                    value = row.get(column, "")
                    if value not in ("", None):
                        latest[key] = value

    parts = [f"{key}={latest.get(key, 'nan')}" for key in _SUMMARY_METRICS]
    return "SUMMARY: " + " ".join(parts)


def main() -> None:
    """Parse arguments and launch RF-DETR+ training."""
    args = parse_args_with_yaml(build_parser)

    run_name = args.run or f"{datetime.datetime.now():%Y%m%d-%H%M%S}-{args.model}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_resolved_config(args, run_dir / "config.resolved.yaml")

    use_tb, use_wandb = resolve_logger_flags(args.logger)
    model_cls, divisor = _MODELS[args.model]

    dataset_dir = args.dataset_dir
    epochs = args.epochs
    batch_size = args.batch_size
    grad_accum_steps = args.grad_accum_steps
    num_workers = args.num_workers
    resolution = args.resolution

    if args.smoke_test is not None:
        # Fast plumbing check: real fine-tune path (pretrained weights) on a tiny
        # subset for a single epoch. divisor pins the resolution grid per variant.
        epochs = 1
        batch_size = min(batch_size, 2)
        grad_accum_steps = 1
        num_workers = 0
        if resolution is not None and resolution % divisor:
            raise SystemExit(f"--resolution must be a multiple of {divisor} for {args.model}")
        subset_dir = build_smoke_subset(
            Path(args.dataset_dir),
            run_dir / "_smoke_dataset",
            n_images=max(1, args.smoke_test) * batch_size,
            seed=args.csv_split_seed,
        )
        dataset_dir = str(subset_dir)
        print(f"[smoke_test] subset={dataset_dir} batches/split={args.smoke_test}")

    # Route W&B to the requested entity (team/org). WandbLogger reads WANDB_ENTITY.
    if use_wandb and args.wandb_entity:
        os.environ["WANDB_ENTITY"] = args.wandb_entity

    # Inject the W&B image-logging callback. model.train() builds its own PTL
    # trainer and discards custom callbacks, so we wrap rfdetr's build_trainer to
    # append ours to the trainer it returns (before .fit()).
    if use_wandb and args.log_images:
        import rfdetr.training as rftrain

        from tools.wandb_image_logger import WandbImageLogger

        class_names = load_class_names(dataset_dir)
        _orig_build_trainer = rftrain.build_trainer

        def _build_trainer_with_image_logger(*a, **kw):
            trainer = _orig_build_trainer(*a, **kw)
            trainer.callbacks.append(WandbImageLogger(class_names, max_images=args.log_images_count))
            return trainer

        rftrain.build_trainer = _build_trainer_with_image_logger

    model = model_cls(accept_platform_model_license=True)

    train_kwargs = {
        "dataset_dir": dataset_dir,
        "output_dir": str(run_dir),
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "lr": args.lr,
        "lr_encoder": args.lr_encoder,
        "num_workers": num_workers,
        "tensorboard": use_tb,
        "wandb": use_wandb,
        "project": args.project,
        "run": run_name,
        "checkpoint_interval": args.checkpoint_interval,
        "eval_interval": 1,
    }
    if resolution is not None:
        train_kwargs["resolution"] = resolution
    if args.device is not None:
        train_kwargs["device"] = args.device
    if args.resume:
        train_kwargs["resume"] = args.resume
    if args.pin_memory is not None:
        train_kwargs["pin_memory"] = args.pin_memory
    if args.persistent_workers is not None:
        train_kwargs["persistent_workers"] = args.persistent_workers

    model.train(**train_kwargs)

    summary = summarize_metrics(run_dir)
    print(summary)
    print(f"[done] run dir: {run_dir}")


if __name__ == "__main__":
    main()
