#!/usr/bin/env bash
# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
#
# End-to-end smoke test for the RF-DETR+ training scaffold. Exercises the full
# pipeline (train → viewer manifest → predict-folder → report → ONNX export) on
# a tiny subset so the plumbing is validated without a real training run.
#
# This is an object-detection model, so the metrics are mAP/F1 — there is no
# segmentation Contour mIoU.
#
# Runs on CPU: this box's GPU driver (CUDA 12.8) predates the installed
# torch+cu130 build, so CUDA is hidden. W&B runs in offline mode (no API key
# needed). On a GPU host, drop CUDA_VISIBLE_DEVICES / --device cpu / --resolution.
set -euo pipefail
cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES=""
export WANDB_MODE=offline
export WANDB_SILENT=true

RUN=smoke
RUN_DIR="runs/${RUN}"
OUT_PRED="out"
RES=160          # small multiple of patch_size*num_windows (20) for fast CPU training
ONNX_SIZE="160,160"   # export at the model's own grid so PE interpolation is identity

UV="uv run --group train"

pass() { printf '  \033[32mPASS\033[0m %s\n' "$1"; }
fail() { printf '  \033[31mFAIL\033[0m %s\n' "$1"; exit 1; }
assert_file() { compgen -G "$1" > /dev/null || fail "expected file(s): $1"; pass "found $1"; }

rm -rf "${RUN_DIR}" "${OUT_PRED}"

echo "==> [1/6] train (smoke, 1 epoch, both loggers)"
# --epochs 1 on the CLI must beat epochs:50 in the YAML (override-chain check).
$UV python train.py \
  --config configs/default.yaml \
  --smoke_test 3 --epochs 1 \
  --run "${RUN}" --device cpu --resolution "${RES}" \
  2>&1 | tee "/tmp/${RUN}_train.log"

echo "==> verify training artifacts"
assert_file "${RUN_DIR}/config.resolved.yaml"
assert_file "${RUN_DIR}/events.out.tfevents.*"          # TensorBoard
assert_file "${RUN_DIR}/wandb/*run-*"                   # Weights & Biases (offline)
assert_file "${RUN_DIR}/checkpoint_best_regular.pth"    # checkpoint
for token in "train_loss=" "val_loss=" "F1=" "mAP_50="; do
  grep -q "${token}" "/tmp/${RUN}_train.log" || fail "training log missing '${token}'"
  pass "log contains ${token}"
done
CKPT="${RUN_DIR}/checkpoint_best_regular.pth"

echo "==> [2/6] dataset viewer manifest"
$UV python tools/viewer/build_viewer_manifest.py --limit 50
assert_file "tools/viewer/manifest.json"
$UV python -c "import json,sys; n=len(json.load(open('tools/viewer/manifest.json'))['samples']); print('samples:',n); sys.exit(0 if n>=1 else 1)" \
  || fail "manifest has no samples"
pass "manifest has >= 1 sample"

echo "==> [3/6] predict-folder on 2 sample images"
SAMPLE_DIR="/tmp/${RUN}_samples"
rm -rf "${SAMPLE_DIR}"; mkdir -p "${SAMPLE_DIR}"
# Two real images from the validation split.
i=0
for img in data/processed/car_parts_det_rfdetr/valid/*.jpg; do
  cp -L "${img}" "${SAMPLE_DIR}/" && i=$((i+1))
  [ "${i}" -ge 2 ] && break
done
$UV python tools/predict_folder.py --checkpoint "${CKPT}" --input_dir "${SAMPLE_DIR}" --out "${OUT_PRED}" --device cpu
assert_file "${OUT_PRED}/overlays/*.png"

echo "==> [4/6] metrics report (--top_n 4)"
$UV python tools/report.py --checkpoint "${CKPT}" --top_n 4 \
  --dataset_dir "${RUN_DIR}/_smoke_dataset" --split valid --max_samples 0
REPORT="$(ls -t reports/*/report.html | head -1)"
[ -s "${REPORT}" ] || fail "report.html missing or empty"
grep -q "mAP@50" "${REPORT}" || fail "report.html missing detection-metric cell (mAP@50)"
pass "report.html exists, non-empty, contains mAP@50 cell -> ${REPORT}"

echo "==> [5/6] ONNX export + parity check"
$UV python tools/export_onnx.py --checkpoint "${CKPT}" --input_size "${ONNX_SIZE}" --check 2>&1 | tee "/tmp/${RUN}_onnx.log"
assert_file "${RUN_DIR}/model.onnx"
grep -q "parity OK" "/tmp/${RUN}_onnx.log" || fail "ONNX parity check did not pass"
pass "ONNX exported and parity OK"

echo "==> [6/6] done"
printf '\n\033[32mSMOKE TEST PASSED\033[0m — full pipeline ran end-to-end.\n'
