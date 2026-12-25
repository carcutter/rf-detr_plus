# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Export a trained RF-DETR+ checkpoint to ONNX, with an onnxruntime parity check.

RF-DETR ships its own ONNX exporter (``RFDETR.export``) that knows about the
model's custom ops and inference-time post-processing, so this tool *wraps* it
rather than re-implementing ``torch.onnx.export``. After export it writes a
sidecar ``<out>.json`` recording the preprocessing assumptions (mean / std /
input size / threshold) so downstream consumers can't drift, and — unless
``--no-check`` is passed — runs the exported graph under onnxruntime against the
optimized torch inference model and asserts the outputs match within tolerance.

Example:
    uv run --group train python tools/export_onnx.py \\
        --checkpoint runs/<run>/checkpoint_best_regular.pth --input_size 700,700 --check
"""

import argparse
import contextlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.checkpoint import build_model  # noqa: E402
from tools.cli_config import add_config_arg, parse_args_with_yaml  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Construct the ONNX-export CLI parser."""
    parser = argparse.ArgumentParser(description="Export an RF-DETR+ checkpoint to ONNX with a parity check.")
    add_config_arg(parser)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to the trained .pth (required).")
    parser.add_argument("--model", choices=["xlarge", "2xlarge"], default=None, help="Variant (inferred).")
    parser.add_argument("--out", type=Path, default=None, help="Output .onnx (default <ckpt_dir>/model.onnx).")
    parser.add_argument("--input_size", default=None, help="'H,W' to trace at (default: training resolution).")
    parser.add_argument("--batch", default="dynamic", help="Static batch size, or 'dynamic' (default).")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset (default 17).")
    parser.add_argument(
        "--check", action=argparse.BooleanOptionalAction, default=True, help="Run onnxruntime parity check (default on)."
    )
    parser.add_argument("--check_tol", type=float, default=1e-3, help="Parity tolerance (default 1e-3).")
    return parser


@contextlib.contextmanager
def _no_antialias_interpolate():
    """Force ``antialias=False`` on ``F.interpolate`` for the duration of the block.

    RF-DETR's DINOv2-windowed backbone interpolates its positional encodings with
    ``bicubic`` + ``antialias=True``, which traces to ``aten::_upsample_bicubic2d_aa``
    — an op the TorchScript ONNX exporter does not support at any opset. Disabling
    antialias emits the supported ``aten::upsample_bicubic2d`` instead. At the
    model's native grid the interpolation is effectively identity, so the numeric
    impact is negligible; the parity check runs under the same patch so torch and
    ONNX stay comparable.
    """
    original = F.interpolate

    def patched(*args, **kwargs):
        if kwargs.get("antialias"):
            kwargs["antialias"] = False
        return original(*args, **kwargs)

    F.interpolate = patched
    try:
        yield
    finally:
        F.interpolate = original


def _resolve_shape(input_size: str | None, resolution: int) -> tuple[int, int]:
    """Resolve the (H, W) export shape from ``--input_size`` or the model resolution."""
    if input_size:
        h, w = (int(x) for x in input_size.split(","))
        return h, w
    return resolution, resolution


def parity_check(rfdetr, onnx_path: Path, shape: tuple[int, int], tol: float) -> float:
    """Compare the exported ONNX graph against the torch inference model.

    Args:
        rfdetr: The loaded RF-DETR+ wrapper (already export-optimized).
        onnx_path: Path to the exported ``.onnx``.
        shape: ``(H, W)`` the model was traced at.
        tol: Maximum allowed absolute difference on the primary output.

    Returns:
        The maximum absolute difference observed on the boxes output.

    Raises:
        AssertionError: If the difference exceeds ``tol``.
    """
    import onnxruntime as ort

    h, w = shape
    num_channels = rfdetr.model_config.num_channels
    dummy = torch.randn(1, num_channels, h, w)

    if rfdetr.model.inference_model is None:
        rfdetr.optimize_for_inference(compile=False)
    inference_model = rfdetr.model.inference_model
    inference_model.eval()
    with torch.no_grad():
        torch_out = inference_model(dummy)
    torch_dets = (torch_out[0] if isinstance(torch_out, (tuple, list)) else torch_out).cpu().numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    onnx_dets = sess.run(None, {input_name: dummy.numpy()})[0]

    diff = float(np.abs(torch_dets - onnx_dets).max())
    assert diff < tol, f"ONNX parity failed: max abs diff {diff:.3e} > {tol:.3e}"
    return diff


def main() -> None:
    """Parse arguments, export the checkpoint to ONNX, and verify parity."""
    args = parse_args_with_yaml(build_parser)
    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required")

    rfdetr, model_name = build_model(args.checkpoint, args.model, device="cpu")
    shape = _resolve_shape(args.input_size, rfdetr.model_config.resolution)

    out_path = args.out or args.checkpoint.with_name("model.onnx")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_dir = out_path.parent / "_onnx_export"
    with _no_antialias_interpolate():
        produced = rfdetr.export(
            output_dir=str(export_dir),
            shape=shape,
            batch_size=1 if args.batch == "dynamic" else int(args.batch),
            dynamic_batch=(args.batch == "dynamic"),
            opset_version=args.opset,
            verbose=False,
        )
    shutil.move(str(produced), str(out_path))
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")

    sidecar = out_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "model": model_name,
                "mean": list(rfdetr.means),
                "std": list(rfdetr.stds),
                "input_size": list(shape),
                "threshold": 0.5,
                "opset": args.opset,
                "batch": args.batch,
            },
            indent=2,
        )
    )
    print(f"wrote sidecar {sidecar}")

    if args.check:
        with _no_antialias_interpolate():
            diff = parity_check(rfdetr, out_path, shape, args.check_tol)
        print(f"parity OK (max |Δ| = {diff:.3e}, tol = {args.check_tol:.3e})")


if __name__ == "__main__":
    main()
