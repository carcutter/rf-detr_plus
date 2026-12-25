#!/usr/bin/env bash
# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
#
# Wait until the GPU is free, then launch the 300-epoch RF-DETR+ fine-tune with
# both TensorBoard and W&B logging. Polls every 10 minutes. Uses
# `uv run --no-sync` so the CUDA-12.8-compatible torch (2.11+cu128) installed in
# the venv is NOT reverted to the lockfile's incompatible 2.12+cu130 build.
set -uo pipefail
cd "$(dirname "$0")"

RUN="xlarge-300ep-20260620"
POLL_SECONDS=600          # 10 minutes
MEM_FREE_THRESHOLD_MIB=2000

gpu_free() {
    local apps mem
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' | wc -l)
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ "${apps:-1}" -eq 0 ] && [ "${mem:-999999}" -lt "${MEM_FREE_THRESHOLD_MIB}" ]
}

echo "[$(date)] waiting for GPU to free (poll every ${POLL_SECONDS}s)..."
until gpu_free; do
    echo "[$(date)] GPU busy: mem_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1)," \
         "apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || echo 0)"
    sleep "${POLL_SECONDS}"
done

echo "[$(date)] GPU is free — launching training: run=${RUN}, epochs=300, loggers=tensorboard+wandb"
exec uv run --no-sync python train.py \
    --config configs/default.yaml \
    --epochs 300 \
    --logger both \
    --device cuda:0 \
    --run "${RUN}"
