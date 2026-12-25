# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Run an RF-DETR+ checkpoint over a folder of images and write box overlays.

Batch inference decoupled from training. For every image in ``--input_dir`` this
writes ``overlays/<stem>.png`` (the image with predicted bounding boxes painted
on) and an ``index.html`` that pages through ``[image | overlay]`` rows.

This is object detection, so there are no segmentation masks — only box
overlays. Inference goes through ``model.predict()``, which applies the model's
own training-time preprocessing (resize to the model's square resolution,
ImageNet normalization). Reusing that path is deliberate: re-implementing
preprocessing here is the #1 cause of "great val metrics, garbage real-world
predictions". Off-aspect inputs are handled by rfdetr's square pad-and-resize.

Example:
    uv run --group train python tools/predict_folder.py \\
        --checkpoint runs/<run>/checkpoint_best_regular.pth \\
        --input_dir samples/ --out out/
"""

import argparse
import base64
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.checkpoint import build_model  # noqa: E402
from tools.cli_config import add_config_arg, parse_args_with_yaml  # noqa: E402


def _color(class_id: int) -> tuple[int, int, int]:
    """Stable RGB color for a class id (golden-angle hue)."""
    import colorsys

    r, g, b = colorsys.hsv_to_rgb((class_id * 0.381966) % 1.0, 0.8, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def _gather_images(input_dir: Path, exts: list[str], limit: int | None) -> list[Path]:
    """Collect image paths under ``input_dir`` matching ``exts`` (sorted, capped)."""
    paths = sorted(p for p in input_dir.iterdir() if p.suffix.lower().lstrip(".") in exts)
    return paths[:limit] if limit else paths


def draw_overlay(image: Image.Image, detections, class_names: list[str]) -> Image.Image:
    """Paint predicted boxes + labels onto a copy of ``image``.

    Args:
        image: Source RGB image.
        detections: A ``supervision.Detections`` with ``xyxy`` / ``class_id`` /
            ``confidence``.
        class_names: Index-aligned class names for labelling.

    Returns:
        A new image with boxes drawn.
    """
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    boxes = detections.xyxy
    class_ids = detections.class_id if detections.class_id is not None else [0] * len(boxes)
    confidences = detections.confidence if detections.confidence is not None else [1.0] * len(boxes)
    for (x0, y0, x1, y1), class_id, conf in zip(boxes, class_ids, confidences):
        color = _color(int(class_id))
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        name = class_names[int(class_id)] if 0 <= int(class_id) < len(class_names) else str(int(class_id))
        draw.text((x0 + 2, y0 + 2), f"{name} {conf:.2f}", fill=color)
    return out


def _build_index_html(rows: list[tuple[str, str, int]], header: str) -> str:
    """Assemble the scroll-through index.html for input/overlay pairs."""
    def thumb(path: Path) -> str:
        return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()

    cells = "".join(
        f'<tr><td>{name}<br><small>{n} boxes</small></td>'
        f'<td><img src="{thumb(Path(src))}"></td><td><img src="{thumb(Path(ov))}"></td></tr>'
        for name, (src, ov, n) in ((r[0], (r[1], r[2], r[3])) for r in rows)
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>RF-DETR+ predictions</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#14171c;color:#e6e6e6}}
table{{border-collapse:collapse}} td{{border:1px solid #2c3138;padding:6px;vertical-align:top}}
img{{max-width:480px;border-radius:4px}} small{{color:#9aa4b2}} th{{text-align:left}}</style></head>
<body><h1>RF-DETR+ predictions</h1><p>{header}</p>
<table><tr><th>image</th><th>input</th><th>overlay (boxes)</th></tr>{cells}</table></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    """Construct the predict-folder CLI parser."""
    parser = argparse.ArgumentParser(description="Run an RF-DETR+ checkpoint over a folder of images.")
    add_config_arg(parser)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to the trained .pth (required).")
    parser.add_argument("--model", choices=sorted(["xlarge", "2xlarge"]), default=None, help="Variant (inferred).")
    parser.add_argument("--input_dir", type=Path, default=None, help="Folder of images (required).")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (required).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold (default 0.5).")
    parser.add_argument("--ext", default="png,jpg,jpeg", help="Comma-separated extensions to include.")
    parser.add_argument("--limit", type=int, default=None, help="Cap number of images processed.")
    parser.add_argument("--device", default="cpu", help="Torch device (default cpu).")
    return parser


def main() -> None:
    """Parse arguments, run inference over the folder, and write overlays + index."""
    args = parse_args_with_yaml(build_parser)
    if args.checkpoint is None or args.input_dir is None or args.out is None:
        raise SystemExit("--checkpoint, --input_dir and --out are required")

    exts = [e.strip().lower().lstrip(".") for e in args.ext.split(",")]
    images = _gather_images(args.input_dir, exts, args.limit)
    if not images:
        raise SystemExit(f"No images with extensions {exts} found in {args.input_dir}")

    model, model_name = build_model(args.checkpoint, args.model, device=args.device)
    class_names = getattr(model, "class_names", None) or []

    overlays_dir = args.out / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in images:
        image = Image.open(path).convert("RGB")
        detections = model.predict(image, threshold=args.threshold)
        overlay = draw_overlay(image, detections, class_names)
        overlay_path = overlays_dir / f"{path.stem}.png"
        overlay.save(overlay_path)
        rows.append((path.name, str(path), str(overlay_path), len(detections.xyxy)))
        print(f"{path.name}: {len(detections.xyxy)} boxes -> {overlay_path}")

    header = f"model={model_name} · checkpoint={args.checkpoint.name} · threshold={args.threshold} · square pad-and-resize"
    (args.out / "index.html").write_text(_build_index_html(rows, header))
    print(f"Wrote {len(rows)} overlays and {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
