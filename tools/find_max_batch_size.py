# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Probe the largest power-of-2 training batch size an RF-DETR+ model fits on a GPU.

Builds the *actual* training model (RF-DETR+ XLarge / 2XLarge), then runs real
``forward → backward → optimizer.step`` iterations at increasing powers of two
(1, 2, 4, …) until CUDA OOMs. The last surviving size is the ceiling; ``--safe``
reports one power below. The result is a *recommendation* to paste into
``configs/*.yaml`` — it is never written into a config automatically.

Only powers of two are tested: the natural 2x gap between probes is the safety
margin (the next size up already OOM'd). A single forward pass under-counts
memory, so forward+backward+step is the default.

If no usable CUDA device is present (e.g. this box's GPU driver is older than the
installed torch build requires), the probe degrades gracefully: it reports that a
GPU is required rather than thrashing host RAM, and exits 0.

Example:
    uv run --group train python tools/find_max_batch_size.py --input_size 700,700 --safe
"""

import argparse
import gc
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rfdetr_plus import RFDETR2XLarge, RFDETRXLarge
from tools.checkpoint import build_model
from tools.cli_config import add_config_arg, parse_args_with_yaml

_MODELS = {"xlarge": RFDETRXLarge, "2xlarge": RFDETR2XLarge}


def is_pow2(n: int) -> bool:
    """Return True if ``n`` is a positive power of two."""
    return n > 0 and (n & (n - 1)) == 0


def _loss_from_output(out) -> torch.Tensor:
    """Reduce an RF-DETR forward output to a scalar suitable for backward."""
    if torch.is_tensor(out):
        return out.float().sum()
    if isinstance(out, dict):
        terms = [v.float().sum() for v in out.values() if torch.is_tensor(v) and v.is_floating_point()]
        return torch.stack(terms).sum() if terms else torch.zeros((), requires_grad=True)
    raise TypeError(f"Unexpected model output type: {type(out)}")


def _oom(exc: BaseException) -> bool:
    """Return True if ``exc`` is a CUDA out-of-memory error."""
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_oom is not None and isinstance(exc, cuda_oom):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _try_batch(
    module, optimizer, batch: int, h: int, w: int, device: str, do_backward: bool, iters: int, amp: bool
) -> None:
    """Run ``iters`` real training steps at the given batch size (raises on OOM)."""
    for _ in range(iters):
        x = torch.randn(batch, 3, h, w, device=device)
        optimizer.zero_grad(set_to_none=True)
        # bf16 autocast matches rfdetr's bf16-mixed training; no GradScaler needed for bf16.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = _loss_from_output(module(x))
        if do_backward:
            loss.backward()
            optimizer.step()
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def find_max_batch_pow2(module, h, w, device, do_backward, start, hard_cap, warmup, amp) -> int:
    """Double the batch size until OOM and return the last surviving power of two."""
    module.train().to(device)
    optimizer = torch.optim.SGD(module.parameters(), lr=1e-9)

    last_ok = 0
    batch = start
    while batch <= hard_cap:
        try:
            _try_batch(module, optimizer, batch, h, w, device, do_backward, warmup, amp)
            print(f"  B={batch:>5} ok")
            last_ok = batch
            batch *= 2
        except Exception as exc:
            if not _oom(exc):
                raise
            print(f"  B={batch:>5} OOM")
            torch.cuda.empty_cache()
            gc.collect()
            break

    if last_ok == 0:
        raise RuntimeError(f"even start_batch={start} OOM'd — lower it, drop resolution, or use --no_backward")
    return last_ok


def _cuda_usable(device: str) -> bool:
    """Return True if a real allocation succeeds on ``device`` (catches stale drivers)."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return False
    try:
        torch.zeros(1, device=device)
        return True
    except Exception:
        return False


def build_parser() -> argparse.ArgumentParser:
    """Construct the max-batch-size CLI parser."""
    parser = argparse.ArgumentParser(description="Probe the largest power-of-2 training batch size for RF-DETR+.")
    add_config_arg(parser)
    parser.add_argument("--model", choices=sorted(_MODELS), default="xlarge", help="Variant (default xlarge).")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional .pth; build fresh if omitted.")
    parser.add_argument("--input_size", default=None, help="'H,W' (default: training resolution).")
    parser.add_argument("--start_batch", type=int, default=1, help="Power-of-2 start (default 1).")
    parser.add_argument("--max_batch", type=int, default=1024, help="Power-of-2 hard cap (default 1024).")
    parser.add_argument("--device", default="cuda:0", help="Device (default cuda:0).")
    parser.add_argument(
        "--amp", action="store_true", help="Probe under bf16 autocast (matches rfdetr bf16-mixed training)."
    )
    parser.add_argument("--no_backward", action="store_true", help="Forward only (inference; NOT a train batch size).")
    parser.add_argument("--safe", action="store_true", help="Report ceiling // 2 (one power down).")
    parser.add_argument("--warmup_iters", type=int, default=3, help="Iterations per candidate (default 3).")
    parser.add_argument("--out", type=Path, default=None, help="Write the result YAML here.")
    return parser


def main() -> None:
    """Parse arguments and run the batch-size probe."""
    args = parse_args_with_yaml(build_parser)
    if not is_pow2(args.start_batch):
        raise SystemExit(f"start_batch must be a power of 2, got {args.start_batch}")
    if not is_pow2(args.max_batch):
        raise SystemExit(f"max_batch must be a power of 2, got {args.max_batch}")

    if args.checkpoint is not None:
        rfdetr, model_name = build_model(args.checkpoint, args.model, device="cpu")
    else:
        rfdetr, model_name = _MODELS[args.model](accept_platform_model_license=True), args.model
    module = rfdetr.model.model
    resolution = rfdetr.model_config.resolution
    h, w = (int(x) for x in args.input_size.split(",")) if args.input_size else (resolution, resolution)

    if not _cuda_usable(args.device):
        print(f"[warn] no usable CUDA device ({args.device}); a GPU is required for a meaningful probe.")
        print("       Skipping the doubling loop (CPU probing thrashes host RAM and is not authoritative).")
        if args.out:
            args.out.write_text(
                yaml.safe_dump(
                    {"recommended_batch_size": None, "device": "cpu", "note": "CUDA unavailable; rerun on a GPU host"}
                )
            )
        return

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} ({props.total_memory / 1e9:.1f} GB)")
    print(f"Probing {model_name} @ {h}x{w}, backward={not args.no_backward} ...")

    ceiling = find_max_batch_pow2(
        module, h, w, args.device, not args.no_backward, args.start_batch, args.max_batch, args.warmup_iters, args.amp
    )
    recommended = max(1, ceiling // 2) if args.safe else ceiling
    print(f"ceiling={ceiling}  recommended={recommended}")
    print("Paste into configs/*.yaml as `batch_size:` after eyeballing (this is a suggestion, not auto-applied).")

    if args.out:
        args.out.write_text(
            yaml.safe_dump(
                {
                    "recommended_batch_size": recommended,
                    "hard_ceiling": ceiling,
                    "safe_mode": args.safe,
                    "input_size": [h, w],
                    "device": args.device,
                    "backward": not args.no_backward,
                    "amp": args.amp,
                    "gpu_name": torch.cuda.get_device_name(0),
                    "gpu_mem_gb": round(props.total_memory / 1e9, 1),
                    "torch": str(torch.__version__),
                }
            )
        )
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
