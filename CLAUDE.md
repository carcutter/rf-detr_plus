# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

The import above (`AGENTS.md` → `.github/CONTRIBUTING.md` / `copilot-instructions.md`) is the
canonical source for **contribution workflow, TDD, code quality, and CI**. The notes below add the
**concrete code architecture** that isn't spelled out there.

## What this package actually is

RF-DETR+ is a **thin extension package** on top of the base `rfdetr` package (`rfdetr>=1.6.0,<2`,
see `pyproject.toml`). It contributes essentially three things and inherits everything else:

1. **Two model classes** (`RFDETRXLarge`, `RFDETR2XLarge` in `src/rfdetr_plus/models/detection.py`)
    that subclass `rfdetr.detr.RFDETR`. They only override `get_model_config` / `get_train_config`
    and set a `size` literal — all training, inference, export, and dataset logic lives in base `rfdetr`.
2. **Two config classes** (`RFDETRXLargeConfig`, `RFDETR2XLargeConfig`) subclassing `rfdetr.config.ModelConfig`.
    These are the heart of the package: they declare the DINOv2-windowed-base architecture
    (hidden_dim, resolution, patch_size, num_windows, etc.) that defines the XL / 2XL variants.
    `num_windows` is the key difference between XL (1) and 2XL (2); resolution/positional-encoding
    scale with it.
3. **A weights registry** (`src/rfdetr_plus/assets/model_weights.py`): `ModelWeights` subclasses
    `rfdetr.assets.model_weights.ModelWeightsBase`, mapping each variant to a `(filename, url, md5)`
    asset. `pretrain_weights` in each config references these filenames. Weights are downloaded from
    Google Cloud Storage on first use, not bundled.

Because the model classes delegate to base `rfdetr`, **most behavioral changes belong upstream in
`rfdetr`, not here.** Before changing logic in this repo, check whether the relevant code actually
lives in the base package (it usually does).

### Platform license gating

These are platform-licensed models. `RFDETRXLarge.__init__` / `RFDETR2XLarge.__init__` accept and
**discard** an `accept_platform_model_license` kwarg before calling `super().__init__()` — the base
class doesn't know about it. Keep that kwarg-pop behavior when touching the constructors.

### Backward-compat shim

`src/rfdetr_plus/models/downloads.py` exposes a deprecated `PLATFORM_MODELS` dict derived from
`ModelWeights`. It exists only for backward compatibility; new code should use `ModelWeights` directly.

## Commands

This project uses **`uv`** for all dependency management.

```bash
uv sync --all-groups                                              # full dev setup
pre-commit run --all-files                                        # ALWAYS run before committing (ruff, mdformat, prettier, codespell, license headers)

# Tests (CPU is the default for local dev; matches CI)
uv run --no-sync pytest src/ tests/ -m "not gpu" --cov=rfdetr_plus --cov-report=xml
uv run --no-sync pytest src/ tests/ -m gpu                        # GPU-only tests (heavy/slow on CPU)

# Single test / one parametrized case
uv run --no-sync pytest tests/test_inference.py::test_model_inference
uv run --no-sync pytest "tests/test_inference.py::test_coco_detection_inference_benchmark[xlarge-CPU]"

uv build                                                          # build sdist + wheel into dist/
```

## Testing notes

- `tests/conftest.py` provides a session-scoped `download_coco_val` fixture that pulls COCO val2017
    into `data/` (lock-guarded) via base-`rfdetr` helpers, and an autouse `seed_everything` fixture
    (default seed 7, overridable with `@pytest.mark.parametrize("seed_everything", [N], indirect=True)`).
- The COCO benchmark test (`test_coco_detection_inference_benchmark`) is parametrized into small
    CPU smoke cases and `@pytest.mark.gpu`-marked full-accuracy cases that assert mAP@50 / F1
    thresholds. GPU tests run in CI on a dedicated runner with `-n 2` (pytest-xdist).
- Set `COCO_BENCHMARK_DEBUG_DIR` to keep the benchmark's per-run stats JSON instead of writing to tmp.

## Editing conventions specific to this repo

- **Version** is single-sourced from `__version__` in `src/rfdetr_plus/__init__.py` (wired via
    `[tool.setuptools.dynamic]`). Bump it there.
- Every Python file requires the PML 1.0 license header (`src/LICENSE_HEADER.txt`); pre-commit enforces it.
- Public API is re-exported through `__init__.py` files — when adding a model/config, thread it through
    `models/__init__.py` and the package `__init__.py` `__all__` lists.

## Training scaffold

A reproducible fine-tuning harness for the car-parts detection dataset lives alongside the package
(at the repo root + `tools/`). It wraps the base `rfdetr` training stack rather than re-implementing
it. **This is object detection — metrics are mAP/F1; there is no segmentation Contour mIoU.** All
scaffold/training deps are in the `train` dependency group: run scaffold commands with
`uv run --group train …` (the bare package install stays lean).

- **`build_dataset_csv.py`** → `data/index.csv` (columns: `image_path`, `label_path`, `dataset`,
    `split`, `n_boxes`, `width`, `height`). `tools/dataset_index.py` holds the reproducible-split
    helpers (`numpy.default_rng(seed)`, default seed 42).
- **`train.py`** wraps `model.train()`. `--logger {tensorboard,wandb,both}` maps to rfdetr's native
    `tensorboard`/`wandb` TrainConfig flags — **don't hand-roll logging**, rfdetr's `COCOEvalCallback`
    already logs `val/mAP_50`, `val/mAP_50_95`, `val/F1`, etc., and writes `.pth` checkpoints +
    `metrics.csv` + tfevents into the run dir. `--smoke_test N` builds a tiny COCO subset and trains
    one short epoch. The final `SUMMARY:` line is parsed from `metrics.csv`.
- **`tools/`**: `viewer/build_viewer_manifest.py` + `viewer/index.html` (bbox-overlay dataset viewer),
    `report.py` (self-contained HTML metrics report), `predict_folder.py` (box overlays via
    `model.predict()`), `serve.py` (static server, port 8765), `export_onnx.py` (wraps rfdetr's
    exporter), `find_max_batch_size.py` (power-of-2 OOM probe), `checkpoint.py` (shared loader),
    `cli_config.py` (shared `--config` YAML loader).
- **YAML config**: precedence `argparse defaults < --config yaml < CLI flags`; unknown keys raise
    `SystemExit`; resolved config dumped to `runs/<run>/config.resolved.yaml`. `configs/default.yaml`
    is canonical. Accepted by `train.py` and all `tools/*.py` entry points.
- **`./smoke_test.sh`** runs the full pipeline end-to-end (≈a few minutes on CPU) and is the fastest
    way to confirm the scaffold still works after a change.

Environment gotchas (this box): the GPU driver is **CUDA 12.8**, older than the installed
`torch 2.12+cu130` requires, so CUDA is unusable here — scaffold commands run on CPU
(`CUDA_VISIBLE_DEVICES=""`). CI pins torch via the `ci-gpu-pin` group. Two RF-DETR+ export quirks
encoded in `tools/export_onnx.py`: (1) the DINOv2-windowed backbone always traces a bicubic
**antialias** PE-interpolation op that the TorchScript ONNX exporter rejects at every opset, so the
tool forces `antialias=False` during export+parity (numerically identity at the native grid);
(2) `--input_size` must be divisible by `patch_size × num_windows` (20 for XLarge, 40 for 2XLarge).
