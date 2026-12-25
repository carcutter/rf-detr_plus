# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Shared helper for loading a trained RF-DETR+ checkpoint into a model wrapper.

Used by the prediction, ONNX-export, and max-batch-size tools so they all
reconstruct the model the same way: the variant is inferred from (or passed
alongside) the checkpoint, ``num_classes`` is adopted from the checkpoint by
base ``rfdetr``, and the training resolution is read back from the checkpoint's
stored ``args`` so inference matches how the model was trained.
"""

from pathlib import Path

import torch

from rfdetr_plus import RFDETR2XLarge, RFDETRXLarge

MODELS = {"xlarge": RFDETRXLarge, "2xlarge": RFDETR2XLarge}


def read_checkpoint_args(checkpoint: Path) -> dict:
    """Load a checkpoint's stored ``args`` as a plain dict.

    Args:
        checkpoint: Path to the trained ``.pth``.

    Returns:
        The checkpoint's ``args`` mapping (empty dict if absent).
    """
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = ckpt.get("args", {}) or {}
    return args if isinstance(args, dict) else vars(args)


def build_model(checkpoint: Path, model_name: str | None = None, device: str = "cpu"):
    """Construct an RF-DETR+ model from a checkpoint.

    Args:
        checkpoint: Path to the trained ``.pth``.
        model_name: ``"xlarge"`` / ``"2xlarge"``; inferred from the checkpoint's
            stored ``model_name`` when ``None``.
        device: Torch device string for inference.

    Returns:
        A tuple ``(rfdetr, model_name)`` of the loaded wrapper and resolved variant.
    """
    args = read_checkpoint_args(checkpoint)
    if model_name is None:
        model_name = "2xlarge" if "2xlarge" in str(args.get("model_name", "")).lower() else "xlarge"

    kwargs = {"accept_platform_model_license": True, "pretrain_weights": str(checkpoint), "device": device}
    resolution = args.get("resolution")
    if resolution:
        kwargs["resolution"] = int(resolution)
    return MODELS[model_name](**kwargs), model_name
