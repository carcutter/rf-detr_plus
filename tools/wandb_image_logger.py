# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""PyTorch-Lightning callback that logs annotated images to Weights & Biases.

Two panels, both using W&B's native interactive bounding-box overlays
(``wandb.Image(..., boxes=...)``):

* ``train/augmented`` — a batch of post-augmentation training inputs with the
  ground-truth boxes overlaid, so augmentation + label alignment can be eyeballed.
* ``val/predictions`` — a batch of validation inputs with **both** ground-truth
  and predicted boxes overlaid (toggleable in the W&B UI).

RF-DETR+ XLarge / 2XLarge are bounding-box detectors, so the overlays are boxes
(there are no segmentation masks). Boxes are drawn in the model's *transformed*
input space (the padded NestedTensor is cropped back to each sample's valid
region) so GT and predictions line up with the logged pixels without needing the
original image.
"""

import numpy as np
import torch
import wandb
from pytorch_lightning import Callback
from pytorch_lightning.loggers import WandbLogger

# ImageNet normalization used by RF-DETR's transforms (for denormalizing inputs).
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class WandbImageLogger(Callback):
    """Logs augmented train inputs and val GT/prediction overlays to W&B.

    Args:
        class_id_to_name: Mapping of class id to display name for box captions.
        max_images: Max images per panel.
        score_threshold: Minimum confidence for a predicted box to be drawn.
    """

    def __init__(
        self,
        class_id_to_name: dict[int, str] | None = None,
        max_images: int = 8,
        score_threshold: float = 0.3,
    ) -> None:
        self.class_labels = {int(k): str(v) for k, v in (class_id_to_name or {}).items()}
        self.max_images = max_images
        self.score_threshold = score_threshold

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _wandb_run(trainer):
        """Return the active wandb run from the trainer's loggers, or None."""
        for lg in trainer.loggers:
            if isinstance(lg, WandbLogger):
                return lg.experiment
        return None

    def _valid_crop(self, tensors: torch.Tensor, mask: torch.Tensor | None, idx: int):
        """Crop a padded NestedTensor image back to its valid (unpadded) region.

        Returns:
            A tuple ``(chw_tensor, height, width)`` for sample ``idx``.
        """
        img = tensors[idx].detach().float().cpu()
        if mask is not None:
            valid = ~mask[idx].detach().cpu()
            h = int(valid.any(dim=1).sum().item()) or img.shape[1]
            w = int(valid.any(dim=0).sum().item()) or img.shape[2]
            img = img[:, :h, :w]
        return img, img.shape[1], img.shape[2]

    @staticmethod
    def _denormalize(img: torch.Tensor) -> np.ndarray:
        """Undo ImageNet normalization and return an HWC uint8 array."""
        img = (img * _STD + _MEAN).clamp(0, 1)
        return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    def _box_data(self, boxes_cxcywh: torch.Tensor, labels, scores, w: int, h: int) -> list[dict]:
        """Convert normalized cxcywh boxes to W&B pixel-domain box dicts."""
        data = []
        for j in range(boxes_cxcywh.shape[0]):
            cx, cy, bw, bh = (float(v) for v in boxes_cxcywh[j])
            x0 = max(0.0, (cx - bw / 2) * w)
            y0 = max(0.0, (cy - bh / 2) * h)
            x1 = min(float(w), (cx + bw / 2) * w)
            y1 = min(float(h), (cy + bh / 2) * h)
            cid = int(labels[j])
            caption = self.class_labels.get(cid, str(cid))
            entry = {
                "position": {"minX": x0, "minY": y0, "maxX": x1, "maxY": y1},
                "domain": "pixel",
                "class_id": cid,
                "box_caption": caption if scores is None else f"{caption} {float(scores[j]):.2f}",
            }
            if scores is not None:
                entry["scores"] = {"conf": float(scores[j])}
            data.append(entry)
        return data

    def _gt_overlay(self, img_np, boxes_data) -> wandb.Image:
        """Build a wandb.Image with a ground-truth box set."""
        return wandb.Image(img_np, boxes={"ground_truth": {"box_data": boxes_data, "class_labels": self.class_labels}})

    def _gt_pred_overlay(self, img_np, gt_data, pred_data) -> wandb.Image:
        """Build a wandb.Image with both ground-truth and prediction box sets."""
        return wandb.Image(
            img_np,
            boxes={
                "ground_truth": {"box_data": gt_data, "class_labels": self.class_labels},
                "predictions": {"box_data": pred_data, "class_labels": self.class_labels},
            },
        )

    # -- PTL hooks ---------------------------------------------------------

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx: int) -> None:
        """Log the first training batch each epoch with GT box overlays."""
        if batch_idx != 0:
            return
        run = self._wandb_run(trainer)
        if run is None:
            return
        samples, targets = batch
        tensors = samples.tensors if hasattr(samples, "tensors") else samples
        mask = getattr(samples, "mask", None)

        images = []
        for i in range(min(self.max_images, len(targets))):
            img, h, w = self._valid_crop(tensors, mask, i)
            gt = self._box_data(targets[i]["boxes"].detach().cpu(), targets[i]["labels"].detach().cpu(), None, w, h)
            images.append(self._gt_overlay(self._denormalize(img), gt))
        run.log({"train/augmented": images}, step=trainer.global_step)

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx: int) -> None:
        """Log the first validation batch each epoch with GT + predicted overlays."""
        if batch_idx != 0:
            return
        run = self._wandb_run(trainer)
        if run is None:
            return
        samples, targets = batch
        tensors = samples.tensors if hasattr(samples, "tensors") else samples
        mask = getattr(samples, "mask", None)

        # Raw forward in transformed space so predicted boxes align with the logged pixels.
        was_training = pl_module.model.training
        pl_module.model.eval()
        preds = pl_module.model(samples)
        if was_training:
            pl_module.model.train()
        pred_logits = preds["pred_logits"].detach().cpu()
        pred_boxes = preds["pred_boxes"].detach().cpu()
        # Focal/BCE classification head ⇒ per-class sigmoid scores.
        scores_all = pred_logits.sigmoid()

        images = []
        for i in range(min(self.max_images, len(targets))):
            img, h, w = self._valid_crop(tensors, mask, i)
            img_np = self._denormalize(img)
            gt = self._box_data(targets[i]["boxes"].detach().cpu(), targets[i]["labels"].detach().cpu(), None, w, h)

            conf, lbl = scores_all[i].max(dim=-1)
            keep = conf > self.score_threshold
            pred = self._box_data(pred_boxes[i][keep], lbl[keep], conf[keep], w, h)
            images.append(self._gt_pred_overlay(img_np, gt, pred))
        run.log({"val/predictions": images}, step=trainer.global_step)
