# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Post-training HTML metrics report for an RF-DETR+ detection checkpoint.

Loads a trained ``.pth``, evaluates it on a COCO split, and writes a single
self-contained ``report.html`` (inline CSS + base64 thumbnails — safe to email
or zip). The report covers:

* a header (model, checkpoint, dataset, split, date),
* a summary table of detection metrics (mAP@50, mAP@50:95, mAP@75, F1,
  precision, recall, params, latency),
* a per-source-dataset breakdown (``car_segmentation`` / ``license_plate`` /
  ``mirrors`` — parsed from the COCO ``file_name`` prefix),
* a histogram of per-image mAP@50, and
* best/worst examples rendered with GT (green) and predicted (per-class) boxes.

This is object detection, so there is no segmentation ``Contour mIoU``. The
evaluation reuses base ``rfdetr`` machinery (``torchmetrics`` MeanAveragePrecision
and ``rfdetr`` F1 sweep) exactly as ``tests/test_inference.py`` does.

Example:
    uv run --group train python tools/report.py --checkpoint runs/<run>/checkpoint_best_regular.pth --top_n 16
"""

import argparse
import base64
import datetime
import io
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from rfdetr.datasets.coco import CocoDetection, make_coco_transforms_square_div_64
from rfdetr.evaluation.f1_sweep import sweep_confidence_thresholds
from rfdetr.evaluation.matching import build_matching_data, init_matching_accumulator, merge_matching_data
from rfdetr.models.lwdetr import build_criterion_and_postprocessors
from rfdetr.training.callbacks.coco_eval import COCOEvalCallback
from rfdetr.utilities.tensors import collate_fn
from torchmetrics.detection import MeanAveragePrecision

from rfdetr_plus import RFDETR2XLarge, RFDETRXLarge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli_config import add_config_arg, parse_args_with_yaml  # noqa: E402

_MODELS = {"xlarge": RFDETRXLarge, "2xlarge": RFDETR2XLarge}
_NUM_CONF_THRESHOLDS = 101


def _dataset_source(file_name: str) -> str:
    """Return the source-dataset prefix of a COCO ``file_name`` (before ``__``)."""
    stem = os.path.basename(file_name)
    return stem.split("__", 1)[0] if "__" in stem else "unknown"


def _category_color(cat_id: int) -> tuple[int, int, int]:
    """Stable RGB color for a category id (golden-angle hue)."""
    import colorsys

    h = (cat_id * 0.381966) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.8, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def load_model(checkpoint: Path, model_name: str | None) -> tuple[object, object, object, list[str]]:
    """Construct an RF-DETR+ model from a checkpoint.

    Args:
        checkpoint: Path to the trained ``.pth``.
        model_name: ``"xlarge"`` / ``"2xlarge"``; inferred from the checkpoint's
            stored ``model_name`` arg when ``None``.

    Returns:
        A tuple ``(rfdetr, args, model_config, class_names)``.
    """
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {}) or {}
    if not isinstance(ckpt_args, dict):
        ckpt_args = vars(ckpt_args)

    if model_name is None:
        stored = str(ckpt_args.get("model_name", "")).lower()
        model_name = "2xlarge" if "2xlarge" in stored else "xlarge"

    kwargs = {"accept_platform_model_license": True, "pretrain_weights": str(checkpoint)}
    resolution = ckpt_args.get("resolution")
    if resolution:
        kwargs["resolution"] = int(resolution)
    rfdetr = _MODELS[model_name](**kwargs)
    rfdetr.model.model = rfdetr.model.model.to("cpu")

    args = rfdetr.model.args
    if not hasattr(args, "eval_max_dets"):
        args.eval_max_dets = 500
    class_names = getattr(rfdetr.model, "class_names", None) or []
    return rfdetr, args, rfdetr.model_config, class_names


def _f1_from_accumulator(accumulator: dict) -> tuple[float, float, float]:
    """Run the confidence-threshold F1 sweep over an accumulator.

    Args:
        accumulator: A matching accumulator from ``init_matching_accumulator``.

    Returns:
        ``(f1, precision, recall)`` at the best macro-F1 threshold.
    """
    if not accumulator:
        return 0.0, 0.0, 0.0
    class_ids = sorted(accumulator.keys())
    per_class_list = [accumulator[c] for c in class_ids]
    classes_with_gt = [i for i, c in enumerate(class_ids) if accumulator[c]["total_gt"] > 0]
    conf = np.linspace(0.0, 1.0, _NUM_CONF_THRESHOLDS)
    sweep = sweep_confidence_thresholds(per_class_list, conf, classes_with_gt)
    best = max(sweep, key=lambda r: r["macro_f1"], default=None)
    if best is None:
        return 0.0, 0.0, 0.0
    return float(best["macro_f1"]), float(best.get("macro_precision", 0.0)), float(best.get("macro_recall", 0.0))


@torch.no_grad()
def evaluate(rfdetr, args, config, images_root: Path, ann_path: Path, max_samples: int | None):
    """Run inference over a COCO split and gather metrics + per-image records.

    Args:
        rfdetr: Loaded RF-DETR+ wrapper.
        args: Model args (for postprocessors).
        config: Model config (resolution / patch_size / num_windows).
        images_root: Directory of split images.
        ann_path: COCO annotation JSON for the split.
        max_samples: Cap on evaluated images (``None`` = all).

    Returns:
        A dict with overall metrics, per-dataset metrics, per-image scores, and
        rendering records for best/worst examples.
    """
    transforms = make_coco_transforms_square_div_64(
        image_set="val",
        resolution=config.resolution,
        patch_size=config.patch_size,
        num_windows=config.num_windows,
    )
    dataset = CocoDetection(str(images_root), str(ann_path), transforms=transforms)
    coco = dataset.coco
    id_to_fname = {img_id: coco.loadImgs(img_id)[0]["file_name"] for img_id in coco.getImgIds()}
    cat_id_to_name = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}

    if max_samples is not None:
        dataset = torch.utils.data.Subset(dataset, range(min(max_samples, len(dataset))))

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=4, sampler=torch.utils.data.SequentialSampler(dataset),
        drop_last=False, collate_fn=collate_fn, num_workers=os.cpu_count() or 1,
    )
    _, postprocess = build_criterion_and_postprocessors(args)
    eval_converter = COCOEvalCallback(in_notebook=False)

    overall_map = MeanAveragePrecision(
        iou_type="bbox", class_metrics=False,
        max_detection_thresholds=[1, 10, args.eval_max_dets], backend="faster_coco_eval",
    )
    overall_f1 = init_matching_accumulator()
    per_dataset_map: dict[str, MeanAveragePrecision] = defaultdict(
        lambda: MeanAveragePrecision(iou_type="bbox", max_detection_thresholds=[1, 10, args.eval_max_dets],
                                     backend="faster_coco_eval")
    )
    per_dataset_f1: dict[str, dict] = defaultdict(init_matching_accumulator)
    per_dataset_count: dict[str, int] = defaultdict(int)

    rfdetr.model.model.eval()
    per_image = []  # (image_id, file_name, dataset, map50, preds, gts)
    for samples, targets in loader:
        outputs = rfdetr.model.model(samples)
        orig_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocess(outputs, orig_sizes)
        matching_targets = eval_converter._convert_targets(targets)

        overall_map.update(results, matching_targets)
        merge_matching_data(overall_f1, build_matching_data(results, matching_targets))

        for i, target in enumerate(targets):
            image_id = int(target["image_id"])
            fname = id_to_fname.get(image_id, str(image_id))
            source = _dataset_source(fname)
            per_dataset_count[source] += 1
            per_dataset_map[source].update([results[i]], [matching_targets[i]])
            merge_matching_data(per_dataset_f1[source], build_matching_data([results[i]], [matching_targets[i]]))

            single = MeanAveragePrecision(iou_type="bbox", backend="faster_coco_eval")
            single.update([results[i]], [matching_targets[i]])
            map50 = float(single.compute()["map_50"])
            per_image.append((image_id, fname, source, map50, results[i], matching_targets[i]))

    overall = overall_map.compute()
    f1, prec, rec = _f1_from_accumulator(overall_f1)
    overall_metrics = {
        "mAP_50": float(overall["map_50"]), "mAP_50_95": float(overall["map"]),
        "mAP_75": float(overall["map_75"]), "F1": f1, "precision": prec, "recall": rec,
    }

    per_dataset = {}
    for source, count in sorted(per_dataset_count.items()):
        m = per_dataset_map[source].compute()
        df1, dprec, drec = _f1_from_accumulator(per_dataset_f1[source])
        per_dataset[source] = {
            "count": count, "mAP_50": float(m["map_50"]), "mAP_50_95": float(m["map"]),
            "F1": df1, "precision": dprec, "recall": drec,
        }

    return {
        "overall": overall_metrics,
        "per_dataset": per_dataset,
        "per_image": per_image,
        "images_root": images_root,
        "cat_id_to_name": cat_id_to_name,
    }


def _render_example(record, images_root: Path, cat_names: dict, thumb_w: int = 360) -> str:
    """Render one example (GT green + predicted per-class boxes) as a base64 PNG.

    Args:
        record: A per-image tuple ``(image_id, file_name, dataset, map50, preds, gts)``.
        images_root: Directory holding the split images.
        cat_names: Mapping of category id to display name.
        thumb_w: Output thumbnail width in pixels.

    Returns:
        A ``data:image/png;base64,...`` URI string.
    """
    _, fname, _, _, preds, gts = record
    img = Image.open(images_root / fname).convert("RGB")
    draw = ImageDraw.Draw(img)
    for box in gts["boxes"].tolist():
        x0, y0, x1, y1 = box
        draw.rectangle([x0, y0, x1, y1], outline=(40, 220, 40), width=3)
    keep = preds["scores"] > 0.3
    for box, label in zip(preds["boxes"][keep].tolist(), preds["labels"][keep].tolist()):
        x0, y0, x1, y1 = box
        draw.rectangle([x0, y0, x1, y1], outline=_category_color(int(label)), width=2)
        draw.text((x0 + 2, y0 + 2), cat_names.get(int(label), str(label)), fill=_category_color(int(label)))
    img.thumbnail((thumb_w, thumb_w * 2))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _histogram(scores: list[float]) -> str:
    """Build a base64 PNG histogram of per-image mAP@50."""
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(scores, bins=20, range=(0, 1), color="#4f86d6", edgecolor="#1c2026")
    ax.set_xlabel("per-image mAP@50")
    ax.set_ylabel("images")
    ax.set_title("Per-image mAP@50 distribution")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _build_html(meta: dict, results: dict, top_n: int) -> str:
    """Assemble the self-contained report HTML string."""
    o = results["overall"]
    rows = "".join(
        f"<tr><td>{name}</td><td>{d['count']}</td><td>{d['mAP_50']:.3f}</td>"
        f"<td>{d['mAP_50_95']:.3f}</td><td>{d['F1']:.3f}</td>"
        f"<td>{d['precision']:.3f}</td><td>{d['recall']:.3f}</td></tr>"
        for name, d in results["per_dataset"].items()
    )
    per_image = sorted(results["per_image"], key=lambda r: r[3])
    worst = per_image[:top_n]
    best = list(reversed(per_image[-top_n:]))

    def tiles(records):
        return "".join(
            f'<figure><img src="{_render_example(r, results["images_root"], results["cat_id_to_name"])}">'
            f"<figcaption>{r[2]} · mAP@50={r[3]:.3f}<br>{os.path.basename(r[1])[:40]}</figcaption></figure>"
            for r in records
        )

    hist = _histogram([r[3] for r in results["per_image"]])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>RF-DETR+ Report — {meta['model']}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;background:#14171c;color:#e6e6e6}}
h1,h2{{color:#fff}} table{{border-collapse:collapse;margin:8px 0}}
td,th{{border:1px solid #2c3138;padding:6px 12px;text-align:right}} th{{background:#1c2026}}
td:first-child,th:first-child{{text-align:left}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:10px}}
figure{{margin:0;background:#1c2026;border:1px solid #2c3138;border-radius:6px;padding:6px}}
figure img{{width:100%;border-radius:4px}} figcaption{{font-size:12px;color:#9aa4b2;margin-top:4px}}
.kv td:first-child{{color:#9aa4b2}}
</style></head><body>
<h1>RF-DETR+ Evaluation Report</h1>
<table class="kv">
<tr><td>Model</td><td>{meta['model']}</td></tr>
<tr><td>Checkpoint</td><td>{meta['checkpoint']}</td></tr>
<tr><td>Dataset / split</td><td>{meta['dataset']} / {meta['split']}</td></tr>
<tr><td>Val split / seed</td><td>{meta['val_split']} / {meta['csv_split_seed']}</td></tr>
<tr><td>Images evaluated</td><td>{len(results['per_image'])}</td></tr>
<tr><td>Params (M)</td><td>{meta['params_m']:.1f}</td></tr>
<tr><td>Latency (ms/img)</td><td>{meta['latency_ms']:.1f}</td></tr>
<tr><td>Generated</td><td>{meta['date']}</td></tr>
</table>
<h2>Summary metrics</h2>
<table><tr><th>mAP@50</th><th>mAP@50:95</th><th>mAP@75</th><th>F1</th><th>Precision</th><th>Recall</th></tr>
<tr><td>{o['mAP_50']:.3f}</td><td>{o['mAP_50_95']:.3f}</td><td>{o['mAP_75']:.3f}</td>
<td>{o['F1']:.3f}</td><td>{o['precision']:.3f}</td><td>{o['recall']:.3f}</td></tr></table>
<h2>Per-dataset breakdown</h2>
<table><tr><th>Dataset</th><th>Images</th><th>mAP@50</th><th>mAP@50:95</th><th>F1</th><th>Precision</th><th>Recall</th></tr>
{rows}</table>
<h2>Score distribution</h2><img src="{hist}">
<h2>Best {top_n} (highest mAP@50)</h2><div class="grid">{tiles(best)}</div>
<h2>Worst {top_n} (lowest mAP@50)</h2><div class="grid">{tiles(worst)}</div>
</body></html>"""


def build_parser() -> argparse.ArgumentParser:
    """Construct the report CLI parser."""
    parser = argparse.ArgumentParser(description="Generate an HTML metrics report for an RF-DETR+ checkpoint.")
    add_config_arg(parser)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to the trained .pth (required).")
    parser.add_argument("--model", choices=sorted(_MODELS), default=None, help="Variant (inferred if omitted).")
    parser.add_argument("--dataset_dir", type=Path, default=Path("data/processed/car_parts_det_rfdetr"))
    parser.add_argument("--split", default="valid", help="Split subdir to evaluate (default: valid).")
    parser.add_argument("--csv", type=Path, default=Path("data/index.csv"), help="CSV index (recorded in header).")
    parser.add_argument("--val_split", type=float, default=0.2, help="Recorded in the report header.")
    parser.add_argument("--csv_split_seed", type=int, default=42, help="Recorded in the report header.")
    parser.add_argument("--max_samples", type=int, default=200, help="Cap on evaluated images (0 = all).")
    parser.add_argument("--top_n", type=int, default=16, help="Best/worst examples to render.")
    parser.add_argument("--out", type=Path, default=None, help="Output dir (default reports/<model>_<ts>/).")
    return parser


def main() -> None:
    """Parse arguments, evaluate the checkpoint, and write the HTML report."""
    args = parse_args_with_yaml(build_parser)
    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required")

    rfdetr, model_args, config, _ = load_model(args.checkpoint, args.model)
    model_name = args.model or ("2xlarge" if isinstance(rfdetr, RFDETR2XLarge) else "xlarge")

    images_root = args.dataset_dir / args.split
    ann_path = images_root / "_annotations.coco.json"
    max_samples = None if args.max_samples == 0 else args.max_samples

    start = datetime.datetime.now()
    results = evaluate(rfdetr, model_args, config, images_root, ann_path, max_samples)
    elapsed = (datetime.datetime.now() - start).total_seconds()
    n_eval = max(1, len(results["per_image"]))

    params_m = sum(p.numel() for p in rfdetr.model.model.parameters()) / 1e6
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or Path("reports") / f"{model_name}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "model": model_name, "checkpoint": str(args.checkpoint),
        "dataset": str(args.dataset_dir), "split": args.split,
        "val_split": args.val_split, "csv_split_seed": args.csv_split_seed,
        "params_m": params_m, "latency_ms": 1000.0 * elapsed / n_eval,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    html = _build_html(meta, results, args.top_n)
    report_path = out_dir / "report.html"
    report_path.write_text(html)
    print(f"Wrote {report_path} ({report_path.stat().st_size} bytes)")
    print(f"Overall: {results['overall']}")


if __name__ == "__main__":
    main()
