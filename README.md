# RF-DETR+: Large-Scale Detection Models for RF-DETR

[![version](https://badge.fury.io/py/rfdetr-plus.svg)](https://badge.fury.io/py/rfdetr-plus)
[![downloads](https://img.shields.io/pypi/dm/rfdetr-plus)](https://pypistats.org/packages/rfdetr-plus)
[![python-version](https://img.shields.io/pypi/pyversions/rfdetr-plus)](https://badge.fury.io/py/rfdetr-plus)
[![license](https://img.shields.io/badge/license-PML--1.0-blue)](https://github.com/roboflow/rf-detr-plus/blob/main/LICENSE)

[![discord](https://img.shields.io/discord/1159501506232451173?logo=discord&label=discord&labelColor=fff&color=5865f2&link=https%3A%2F%2Fdiscord.gg%2FGbfgXGJ8Bk)](https://discord.gg/GbfgXGJ8Bk)

RF-DETR is the core package in the ecosystem. It provides the full training and inference stack, the {Nano, Small, Medium, Large} model lineup, and the APIs most users build on. RF-DETR+ is an extension package for [RF-DETR](https://github.com/roboflow/rf-detr) that adds the **XLarge** and **2XLarge** detection models for maximum accuracy.

RF-DETR+ models use a DINOv2 vision transformer backbone at higher resolutions and larger feature dimensions than the core RF-DETR lineup, pushing state-of-the-art accuracy on [Microsoft COCO](https://cocodataset.org/#home) and [RF100-VL](https://github.com/roboflow/rf100-vl) while retaining real-time inference speeds. Use RF-DETR for the standard model set and RF-DETR+ when you need the highest-accuracy variants.

## Install

Install RF-DETR+ in a [**Python>=3.10**](https://www.python.org/) environment with `pip`. This will also install [`rfdetr`](https://github.com/roboflow/rf-detr) as a dependency, which provides the core APIs and model definitions.

```bash
pip install rfdetr-plus
```

<details>
<summary>Install from source</summary>

<br>

```bash
pip install git+https://github.com/roboflow/rf-detr-plus.git
```

</details>

## Benchmarks

RF-DETR+ XLarge and 2XLarge sit at the top of the RF-DETR accuracy/latency curve, delivering the highest COCO AP scores in the family. All latency numbers were measured on an NVIDIA T4 using TensorRT, FP16, and batch size 1.

|  Size  |      Class      | COCO AP<sub>50</sub> | COCO AP<sub>50:95</sub> | RF100VL AP<sub>50</sub> | RF100VL AP<sub>50:95</sub> | Latency (ms) | Params (M) | Resolution |                      Package / License                       |
| :----: | :-------------: | :------------------: | :---------------------: | :---------------------: | :------------------------: | :----------: | :--------: | :--------: | :----------------------------------------------------------: |
|   N    |  `RFDETRNano`   |         67.6         |          48.4           |          85.0           |            57.7            |     2.3      |    30.5    |  384x384   | [`rfdetr`](https://github.com/roboflow/rf-detr) / Apache 2.0 |
|   S    |  `RFDETRSmall`  |         72.1         |          53.0           |          86.7           |            60.2            |     3.5      |    32.1    |  512x512   | [`rfdetr`](https://github.com/roboflow/rf-detr) / Apache 2.0 |
|   M    | `RFDETRMedium`  |         73.6         |          54.7           |          87.4           |            61.2            |     4.4      |    33.7    |  576x576   | [`rfdetr`](https://github.com/roboflow/rf-detr) / Apache 2.0 |
|   L    |  `RFDETRLarge`  |         75.1         |          56.5           |          88.2           |            62.2            |     6.8      |    33.9    |  704x704   | [`rfdetr`](https://github.com/roboflow/rf-detr) / Apache 2.0 |
| ⭐ XL  | `RFDETRXLarge`  |         77.4         |          58.6           |          88.5           |            62.9            |     11.5     |   126.4    |  700x700   |              `rfdetr_plus` / [PML 1.0](LICENSE)              |
| ⭐ 2XL | `RFDETR2XLarge` |         78.5         |          60.1           |          89.0           |            63.2            |     17.2     |   126.9    |  880x880   |              `rfdetr_plus` / [PML 1.0](LICENSE)              |

## Run Models

Install RF-DETR+ to use XL and 2XL models alongside the core RF-DETR lineup:

```bash
pip install rfdetr_plus
```

RF-DETR+ models require you to accept the Platform Model License before use. Once accepted, usage mirrors the standard RF-DETR API -- you import the models from `rfdetr_plus` and keep using the `rfdetr` utilities:

```python
import requests
import supervision as sv
from PIL import Image
from rfdetr_plus import RFDETRXLarge
from rfdetr.assets.coco_classes import COCO_CLASSES

model = RFDETRXLarge(accept_platform_model_license=True)

image = Image.open(requests.get("https://media.roboflow.com/dog.jpg", stream=True).raw)
detections = model.predict(image, threshold=0.5)

labels = [f"{COCO_CLASSES[class_id]}" for class_id in detections.class_id]

annotated_image = sv.BoxAnnotator().annotate(image, detections)
annotated_image = sv.LabelAnnotator().annotate(annotated_image, detections, labels)
```

### Train Models

RF-DETR+ models support fine-tuning with the same training API as core RF-DETR. You can train on your own dataset or use datasets from [Roboflow Universe](https://universe.roboflow.com/).

```python
from rfdetr_plus import RFDETRXLarge

model = RFDETRXLarge(accept_platform_model_license=True)
model.train(dataset_dir="path/to/dataset", epochs=50, lr=1e-4)
```

## Training scaffold

This repo ships a reproducible fine-tuning harness for the car-parts detection
dataset, built around the base `rfdetr` training stack. All commands run through
`uv`; training/tooling deps live in the `train` dependency group
(`uv sync --group train`). It is an object-detection task — metrics are
**mAP / F1**, there is no segmentation Contour mIoU.

**End-to-end smoke test.** `./smoke_test.sh` runs the whole pipeline (train →
viewer manifest → predict-folder → metrics report → ONNX export + parity) on a
tiny subset to validate the plumbing. It runs on CPU here (the GPU driver is
older than the installed CUDA-13 torch build) with W&B in offline mode.

### 1. Dataset CSV index

```bash
uv run python build_dataset_csv.py --root data
```

Scans the RF-DETR COCO dataset (`data/processed/car_parts_det_rfdetr/{train,valid,test}`)
and writes `data/index.csv` with columns `image_path`, `label_path`, `dataset`
(source, parsed from the filename prefix before `__`), `split`, `n_boxes`,
`width`, `height`. Missing images are reported per-dataset, never silently
dropped. Use `--include <substring>` to scope to a source dataset. The training
entry point exposes `--val_split` (default `0.2`) and `--csv_split_seed`
(default `42`) for reproducible CSV-pool / smoke-subset splits (same seed ⇒ same
split); standard training uses the dataset's own `train`/`valid` dirs.

### 2. Training + experiment logging

```bash
uv run --group train python train.py --config configs/default.yaml --logger both
```

Wraps `model.train()`. `--logger {tensorboard,wandb,both}` (default `both`) maps
onto rfdetr's native loggers. **W&B** needs `WANDB_API_KEY` in the environment
(and optionally `WANDB_PROJECT`; the project is also set via `--project`); use
`WANDB_MODE=offline` to log without an account. Per-epoch scalars logged by
rfdetr's `COCOEvalCallback` / model module: `train/loss`, `val/loss`,
`val/mAP_50`, `val/mAP_50_95`, `val/mAP_75`, `val/mAR`, `val/F1`,
`val/precision`, `val/recall`, `train/lr`. `--smoke_test N` caps each split to N
batches and forces a single short epoch. View TensorBoard locally with
`uv run --group train tensorboard --logdir runs/`.

### 3. Dataset viewer

```bash
uv run python tools/viewer/build_viewer_manifest.py   # [--limit N] [--datasets ...] [--splits ...]
```

Builds `tools/viewer/manifest.json` from `data/index.csv`. Open the viewer at
`/tools/viewer/` once the server (below) is running. The filter bar offers a
dataset dropdown, split dropdown, filename search, and an "only empty (0 boxes)"
toggle; tiles render images with COCO box overlays and a click opens a full-res
modal. **Scan ~200 random samples before launching a long training run** — it
surfaces empty/mislabeled boxes and source-domain quirks early.

### 4. Metrics report

```bash
uv run --group train python tools/report.py --checkpoint <pth> --top_n 16   # [--split valid] [--max_samples N]
```

Evaluates a checkpoint and writes a self-contained `reports/<model>_<timestamp>/report.html`
(inline CSS + base64 thumbnails — safe to email or zip). Covers summary metrics,
a per-source-dataset breakdown, a per-image mAP@50 histogram, and best/worst
examples (GT green, predictions per-class). `--val_split` / `--csv_split_seed`
must match the training run to evaluate the right held-out set.

### 5. Predict on a folder

```bash
uv run --group train python tools/predict_folder.py --checkpoint <pth> --input_dir <dir> --out <dir> \
    [--threshold 0.5] [--ext png,jpg,jpeg] [--limit N]
```

Writes `<out>/overlays/<stem>.png` (box overlays) and `<out>/index.html`.
Inference goes through `model.predict()`, which applies the model's own
training-time preprocessing (square pad-and-resize at the model resolution,
ImageNet normalization) — reusing that path is deliberate, since preprocessing
drift is the #1 cause of "great val metrics, garbage real-world predictions".

### 6. Local viewer server

```bash
uv run python tools/serve.py [--port 8765] [--root .] [--open]
```

Serves the repo root (default port `8765`, falling back to the next free port up
to `+50`). Prints two URLs: `/tools/viewer/` (dataset viewer) and `/reports/`
(HTML reports). Needed because `file://` blocks loading local images via CORS.

### 7. YAML config

Precedence: **`argparse defaults < --config yaml < CLI flags`** (CLI always
wins). Configs live in `configs/`, with `configs/default.yaml` as the canonical
example. YAML keys must match a flag's `dest` 1:1 — a typo like `batchsize: 16`
raises `SystemExit` listing the unknown keys. The resolved config is dumped to
`runs/<run>/config.resolved.yaml` at the start of training. `--config` is
accepted by `train.py`, `tools/report.py`, `tools/predict_folder.py`,
`tools/export_onnx.py`, and `tools/find_max_batch_size.py`.

### 8. ONNX export

```bash
uv run --group train python tools/export_onnx.py --checkpoint <pth> \
    [--input_size H,W] [--batch dynamic|N] [--opset 17] [--check / --no-check] [--check_tol T]
```

Wraps rfdetr's native exporter, writes the `.onnx` plus a sidecar `<out>.json`
with the preprocessing assumptions (`mean`, `std`, `input_size`, `threshold`) —
downstream consumers should read this rather than guess. `--check` is **on by
default** and asserts `max |torch_out − onnx_out| < tol` (default `1e-3`).
`--input_size` must be divisible by the variant's grid (`patch_size × num_windows`
= 20 for XLarge, 40 for 2XLarge); export at the model's training resolution so
the positional-encoding interpolation is identity. Switch to `onnxruntime-gpu`
for CUDA deployment targets.

### 9. Max batch size

```bash
uv run --group train python tools/find_max_batch_size.py [--input_size H,W] [--safe] [--out result.yaml]
```

Probes the largest **power-of-2** training batch size (real forward + backward +
optimizer step) until CUDA OOMs; the reported ceiling has a built-in 2× margin
(the next power up already OOM'd), and `--safe` reports one power below.
`--no_backward` gives an inference-only number that is **not** safe as a training
batch size. Re-run after a model/resolution/GPU change. The result is a
**suggestion** — paste it into `configs/*.yaml` as `batch_size:` after eyeballing
(it is never auto-applied). Requires a CUDA GPU; on a host without one it reports
that and exits.

## Documentation

Visit the [RF-DETR documentation website](https://rfdetr.roboflow.com) to learn more about training, export, deployment, and the full model lineup.

## License

RF-DETR+ code and model checkpoints are licensed under the Platform Model License 1.0 (PML-1.0). See [`LICENSE`](LICENSE) for details. These models require a [Roboflow](https://roboflow.com) account to run and fine-tune.

The core RF-DETR models (Nano through Large) are available under the Apache License 2.0 in the [`rfdetr`](https://github.com/roboflow/rf-detr) package.

## Acknowledgements

Our work is built upon [LW-DETR](https://arxiv.org/pdf/2406.03459), [DINOv2](https://arxiv.org/pdf/2304.07193), and [Deformable DETR](https://arxiv.org/pdf/2010.04159). Thanks to their authors for their excellent work!

## Citation

If you find our work helpful for your research, please consider citing the following BibTeX entry.

```bibtex
@misc{rf-detr,
    title={RF-DETR: Neural Architecture Search for Real-Time Detection Transformers},
    author={Isaac Robinson and Peter Robicheaux and Matvei Popov and Deva Ramanan and Neehar Peri},
    year={2025},
    eprint={2511.09554},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2511.09554},
}
```

## Contribute

We welcome and appreciate all contributions! If you notice any issues or bugs, have questions, or would like to suggest new features, please [open an issue](https://github.com/roboflow/rf-detr-plus/issues/new) or pull request. By sharing your ideas and improvements, you help make RF-DETR better for everyone.

<p align="center">
    <a href="https://youtube.com/roboflow"><img src="https://media.roboflow.com/notebooks/template/icons/purple/youtube.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949634652" width="3%"/></a>
    <img src="https://raw.githubusercontent.com/ultralytics/assets/main/social/logo-transparent.png" width="3%"/>
    <a href="https://roboflow.com"><img src="https://media.roboflow.com/notebooks/template/icons/purple/roboflow-app.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949746649" width="3%"/></a>
    <img src="https://raw.githubusercontent.com/ultralytics/assets/main/social/logo-transparent.png" width="3%"/>
    <a href="https://www.linkedin.com/company/roboflow-ai/"><img src="https://media.roboflow.com/notebooks/template/icons/purple/linkedin.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949633691" width="3%"/></a>
    <img src="https://raw.githubusercontent.com/ultralytics/assets/main/social/logo-transparent.png" width="3%"/>
    <a href="https://docs.roboflow.com"><img src="https://media.roboflow.com/notebooks/template/icons/purple/knowledge.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949634511" width="3%"/></a>
    <img src="https://raw.githubusercontent.com/ultralytics/assets/main/social/logo-transparent.png" width="3%"/>
    <a href="https://discuss.roboflow.com"><img src="https://media.roboflow.com/notebooks/template/icons/purple/forum.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949633584" width="3%"/></a>
    <img src="https://raw.githubusercontent.com/ultralytics/assets/main/social/logo-transparent.png" width="3%"/>
    <a href="https://blog.roboflow.com"><img src="https://media.roboflow.com/notebooks/template/icons/purple/blog.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949633605" width="3%"/></a>
</p>
