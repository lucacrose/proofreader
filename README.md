# Proofreader 🔍

A cross-platform, PyTorch-free ONNX Runtime vision and scene-text engine for reading Roblox trade screenshots.

[![PyPI](https://img.shields.io/pypi/v/rbx-proofreader?color=blue&label=PyPI)](https://pypi.org/project/rbx-proofreader/)
[![Downloads](https://static.pepy.tech/badge/rbx-proofreader)](https://pepy.tech/project/rbx-proofreader)
[![Python](https://img.shields.io/pypi/pyversions/rbx-proofreader?logo=python&logoColor=white&color=blue)](https://pypi.org/project/rbx-proofreader/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Build Status](https://github.com/lucacrose/proofreader/actions/workflows/build.yml/badge.svg)](https://github.com/lucacrose/proofreader/actions)
[![Runtime](https://img.shields.io/badge/runtime-ONNX%20Runtime-blueviolet)](https://onnxruntime.ai/)
[![YOLO26](https://img.shields.io/badge/model-YOLO26-blueviolet)](https://github.com/ultralytics/ultralytics)

Proofreader converts unstructured Roblox trade screenshots ("proofs") into typed, calibrated Python predictions (`TradePrediction`) or v1-compatible dictionaries. Version 2.0 replaces PyTorch, `transformers`, `ultralytics`, and `easyocr` at inference time with unified **ONNX Runtime** execution across **YOLO26n** UI detection, a compact **MobileNetV4-Conv-Medium** metric embedder trained with Sub-Center ArcFace, and **PP-OCRv4-rec** scene-text recognition.

## Why Proofreader?

Roblox trade screenshots vary widely across light/dark UI themes, desktop/mobile viewports, Discord JPEG/WebP compression, and browser extensions. Manual verification is slow and error-prone. Proofreader automates parsing in milliseconds while providing calibrated confidence scores, Top-K alternatives, bounding boxes, and stage-by-stage timing diagnostics.

## Example

![Example](https://github.com/lucacrose/proofreader/raw/main/docs/assets/example.png)

## ⚡ Performance (v2.0 vs v1.2 Baseline)

Evaluated on an **RTX 5070** GPU and host CPU against the held-out adversarial `eval_test` benchmark ($n=250$ synthetic trade screenshots covering $581$ item cards and $500$ trade sides across 720p–4K desktop/mobile viewports, Discord WebP/JPEG recompression, color shifts, one-sided trades, and occluded cards).

### Accuracy & Calibration (`eval_test`, $n=250$ / $581$ items)

| Pipeline / Provider | Bundle | mAP@50 | mAP@50:95 | Top-1 | Top-3 | 90%-Cov Acc | ECE (15-bin) | AUROC | Robux Exact | Trade Exact Match | Item-Set F1 | Fast-Path Rate |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1.2 Baseline (`pytorch:cuda`) | PyTorch + EasyOCR | 0.9050 | 0.7783 | 72.12% | 72.63% | 80.11% | 0.2312 | 0.9986 | 88.0% | 50.0% | 78.69% | 19.83% |
| **v2.0 TensorRT (`TensorrtExecutionProvider`)** | FP16 (~28.0 MB) | 0.9834 | **0.9027** | **90.88%** | **92.25%** | **99.04%** | 0.1076 | 0.9928 | **92.6%** | **72.8%** | **90.64%** | **78.60%** |
| v2.0 CUDA (`CUDAExecutionProvider`) | FP16 (~28.0 MB) | **0.9848** | 0.9026 | 90.71% | 92.08% | **99.04%** | 0.1059 | **0.9929** | 92.4% | 72.0% | 90.47% | **78.60%** |
| v2.0 CPU (`CPUExecutionProvider`) | INT8 + FP32 OCR (~29.7 MB) | 0.9805 | 0.8986 | 89.16% | 90.88% | 97.51% | **0.1011** | 0.9813 | **92.6%** | 69.6% | 88.93% | 76.54% |

<details>
<summary>Visibility breakdown on <code>eval_test</code> (TensorRT FP16): 94.29% Top-1 / 95.71% Top-3 on identifiable items</summary>

Of the $581$ item cards in `eval_test`, $21$ were generated with both the thumbnail and item name simultaneously occluded (`0.0%` identifiable signal). Across the remaining $560$ identifiable cards:

| Visibility Regime | Cards | Top-1 | Top-3 |
|:---|---:|---:|---:|
| Thumbnail visible & name visible | 376 | **99.20%** | **99.47%** |
| Name hidden, thumbnail visible | 87 | **98.85%** | **98.85%** |
| Thumbnail hidden, name visible (OCR rescue) | 97 | **71.13%** | **78.35%** |
| **All identifiable items** | **560** | **94.29%** | **95.71%** |

</details>

### End-to-End Latency (`eval_test`, $n=250$, 3-image warmup)

| Provider | P50 Total | P95 Total | P99 Total | Mean Total | Median Stage Breakdown (`detect` / `embed` / `ocr`) | Warm `example.png` Median |
|:---|---:|---:|---:|---:|:---|---:|
| **TensorRT FP16 (`TensorrtExecutionProvider`)** | **15.64 ms** | **27.68 ms** | **33.74 ms** | **16.02 ms** | `5.25` / `3.21` / `1.86` ms | 30.59 ms |
| CPU INT8 (`CPUExecutionProvider`) | 56.95 ms | 102.76 ms | 114.22 ms | 60.94 ms | `29.26` / `8.46` / `5.37` ms | 93.10 ms |
| CUDA FP16 (`CUDAExecutionProvider`) | 90.67 ms | 181.76 ms | 455.42 ms | 94.76 ms | `11.10` / `64.16` / `32.08` ms | 59.53 ms |
| v1.2 Baseline (`pytorch:cuda`) | 45.39 ms | 104.12 ms | 134.18 ms | 49.84 ms | `10.95` / `6.07` / `16.96` ms | — |

> [!NOTE]
> `eval_test` is an adversarial synthetic stress split designed for v2.0 regression testing (and differs from the private v1.2 real-world screenshot sample). `CoreMLExecutionProvider`, `DmlExecutionProvider`, and `OpenVINOExecutionProvider` are wired in `RuntimeBackend` and `pyproject.toml`, but were not benchmarked natively on the Windows/RTX 5070 test host. On CUDA without pre-warmed TensorRT engines, `CUDAExecutionProvider` starts in ~0.3–0.8s with no ahead-of-time engine build, whereas TensorRT incurs a one-time engine compilation pass stored in the cache directory.

## ✨ Key Features

- **Zero Heavy Runtime Dependencies:** Runtime installs require only `onnxruntime`, `numpy`, `opencv-python-headless`, `rapidfuzz`, `requests`, and `platformdirs`—no PyTorch, CUDA toolkit bloat in CPU installs, Transformers, Ultralytics, or EasyOCR.
- **28 MB Asset Footprint:** Automatically downloads and SHA-256-verifies only the ONNX bundle matching your active provider (`28.01 MB` FP16 + shared assets; `29.67 MB` CPU INT8 + shared assets) via `manifest.json`, with atomic file caching.
- **Visual Fast-Path + OCR Fallback:** High-confidence temperature-calibrated visual matches skip OCR (`78.60%` fast-path hit rate on `eval_test`), while occluded or ambiguous cards trigger batched `PP-OCRv4-rec` and multimodal fusion.
- **Typed Predictions & Confidence Calibration:** Every predicted item includes calibrated Top-K candidates, decision provenance (`DecisionSource`), visual margin, raw OCR text/confidence, and full per-stage timings.
- **Layout-Invariant Resolution:** Correctly handles incoming/outgoing headers, single-sided trades, arbitrary screen resolutions (720p–4K/mobile), Robux detection deduplication, and multi-line wrapped item names.

## 💻 Quick Start

### Installation

```bash
# Default CPU / macOS CoreML install
pip install rbx-proofreader

# Optional hardware-accelerated execution providers
pip install "rbx-proofreader[cuda]"       # NVIDIA CUDA / TensorRT (Linux & Windows)
pip install "rbx-proofreader[directml]"   # Windows AMD / Intel / NVIDIA GPUs
pip install "rbx-proofreader[openvino]"   # Intel CPUs / integrated GPUs
```

### Usage

#### Typed v2.0 API (Recommended)

```python
import proofreader

# Accepts file path, Path, NumPy BGR ndarray, bytes, or BytesIO
result = proofreader.analyze_trade(
    "trade_proof.png",
    conf_threshold=0.25,
    top_k=3,
    device="auto",  # "auto" | "tensorrt" | "cuda" | "coreml" | "directml" | "openvino" | "cpu"
)

print(f"Provider: {result.provider} | Split: {result.split_method}")
print(f"Total latency: {result.latency.total_ms:.2f} ms")

for item in result.outgoing.items:
    print(f"OUT: {item.name} (id={item.id}, conf={item.confidence:.3f}, src={item.decision_source})")

print(f"Robux In: {result.incoming.robux_value}")
```

For repeated calls or custom batch processing, reuse a single `TradeEngine` instance:

```python
from proofreader import TradeEngine

engine = TradeEngine(device="cuda", top_k=5)
predictions = engine.analyze_batch(["trade_1.png", "trade_2.png"])
```

#### Backward-Compatible v1.x Helper

```python
import proofreader

# Returns legacy {"outgoing": {...}, "incoming": {...}} dictionary
data = proofreader.get_trade_data("trade_proof.png")
print(data["outgoing"]["item_count"], data["incoming"]["robux_value"])
```

> [!TIP]
> **Cache & Offline Bundles:** Models cache lazily inside `platformdirs.user_cache_dir("rbx-proofreader")` (overridable via `PROOFREADER_CACHE_DIR`). When running from a source checkout, `AssetManager` also checks `src/assets/release_v2` before downloading, or you can pass `bundle_dir=...` explicitly.

## 🧩 How It Works

1. **Detection (`ONNXDetector`):** Single batched forward pass with `YOLO26n` (`640×640` letterboxed) detecting `item_card`, `item_thumb`, `item_name`, `robux_line`, `robux_value`, `outgoing_header`, and `incoming_header`.
2. **Spatial Resolution (`SpatialResolver`):** Splits trade sides via detected headers (`header_incoming` / `header_outgoing`) or scale-relative card gap heuristics (`gap_heuristic`), assigns names/thumbnails 1-to-1 by `IoA × confidence`, deduplicates overlapping Robux predictions, and sorts rows in scale-invariant grid order.
3. **Metric Embedding (`VisualEmbedder`):** Encodes all detected thumbnails in a single ONNX batch through `MobileNetV4-Conv-Medium`, scoring L2-normalized embeddings against all 2,671 catalog prototypes with post-hoc temperature scaling (`T*`).
4. **Fast-Path & Scene-Text Recognition (`ONNXTextRecognizer`):** Cards passing the calibrated fast-path gate (`prob >= 0.97`, `cosine >= 0.65`, `margin >= 0.20`) skip OCR; remaining item names (split into single lines via horizontal edge projection) and Robux crops (masked CTC decoding over `{blank, 0-9, ','}`) run in width-bucketed `PP-OCRv4-rec` ONNX batches.
5. **Multimodal Fusion (`MultimodalFusion`):** Linear logistic fusion over visual log-probabilities, cosine similarity, RapidFuzz catalog string match scores, and OCR confidence, emitting calibrated probabilities and Top-K candidates.

![Diagram](https://github.com/lucacrose/proofreader/raw/main/docs/assets/flow_diagram.png)

## 📊 Output Schema (`schema.py`)

`analyze_trade()` and `TradeEngine.analyze()` return a `TradePrediction` dataclass (with `.to_dict()` and `.to_legacy_dict()` serializers):

### `TradePrediction`

| Field | Type | Description |
|:---|:---|:---|
| `outgoing` | `TradeSidePrediction` | Outgoing items (`.items`, `.item_count`) and optional `.robux` (`RobuxPrediction`, `.robux_value`). |
| `incoming` | `TradeSidePrediction` | Incoming items and optional Robux prediction. |
| `detections` | `list[Detection]` | Raw YOLO boxes with `class_id`, `label`, `confidence`, `bbox_xyxy`, and `bbox_norm`. |
| `split_y` | `float` | Vertical coordinate separating outgoing and incoming regions. |
| `split_method` | `SplitMethod` | `"header_incoming"`, `"header_outgoing"`, `"gap_heuristic"`, or `"single_side"`. |
| `image_size` | `tuple[int, int]` | Input image `(width, height)`. |
| `model_version` | `str` | Active release manifest version (e.g., `"2.0.0"`). |
| `provider` | `str` | Active ONNX Runtime Execution Provider name. |
| `latency` | `LatencyBreakdown` | `preprocess_ms`, `detect_ms`, `resolve_ms`, `embed_ms`, `ocr_ms`, `fusion_ms`, `total_ms`. |

### `ItemPrediction` & `ItemCandidate`

| Type | Key Fields |
|:---|:---|
| `ItemPrediction` | `top_k: list[ItemCandidate]`, `.best` / `.id` / `.name` / `.confidence` properties, `det_confidence`, `card_bbox`, `thumb_bbox`, `name_bbox`, `visual_margin`, `ocr_triggered`, `ocr_raw_text`, `ocr_confidence`, `decision_source` (`"visual_fastpath"`, `"multimodal_fusion"`, `"visual_only"`, `"ocr_only"`, `"unresolved"`). |
| `ItemCandidate` | `id: int`, `name: str`, `confidence: float`, `visual_prob: Optional[float]`, `visual_cosine: Optional[float]`, `ocr_score: Optional[float]`. |
| `RobuxPrediction` | `value: int`, `confidence: float`, `raw_text: str`, `char_confidences: list[float]`, `line_bbox`, `value_bbox`, `det_confidence`. |

## 🔄 Upgrading from v1.x to v2.0

- **`get_trade_data()` continues to work** for existing integrations and returns `.to_legacy_dict()`, accepting `device`, `precision`, and `bundle_dir` optional kwargs.
- **Migrate to `analyze_trade()` or `TradeEngine`** to access `top_k` candidates, calibrated confidence scores, per-stage `latency`, `detections`, `RobuxPrediction.confidence`, and `analyze_batch()`.
- **Replace PyTorch GPU setup with `rbx-proofreader[cuda]`**: remove manual `torch`/`torchvision`/`easyocr` installs from production environments; if using `device="auto"`, NVIDIA machines automatically try `TensorrtExecutionProvider` -> `CUDAExecutionProvider` -> `CPUExecutionProvider` (or pass `device="cuda"` for instant cold startup).

## 🏗️ Development, Training & Evaluation

Training, calibration, and ONNX export require the `[train]` optional extra:

```bash
git clone https://github.com/lucacrose/proofreader.git
cd proofreader
pip install -e ".[train]"
playwright install chromium

# 1. Sync Roblox item catalog & thumbnails
python scripts/setup_items.py

# 2. Generate synthetic screenshots & train detector/embedder
python scripts/train_models.py

# 3. Fit temperature scaling T*, fast-path thresholds, and fusion weights
python -m proofreader.train.calibrate \
  --manifest src/proofreader/train/dataset/eval_cal/annotations_val.jsonl \
  --detector-onnx src/assets/release_v2/detector_fp16.onnx \
  --embedder-onnx src/assets/release_v2/embedder_fp16.onnx \
  --prototypes src/assets/weights/prototypes_mobilenetv4_conv_medium.npz \
  --ocr-onnx src/assets/weights/ocr_rec_fp32.onnx \
  --ocr-vocab src/assets/weights/ocr_vocab.txt \
  --item-db src/assets/database/item_database.json \
  --output-fusion-json src/assets/weights/fusion_config.json

# 4. Export FP16 & INT8 ONNX bundles + manifest.json
python -m proofreader.train.export_onnx \
  --yolo-pt src/assets/weights/yolo_v2.pt \
  --embedder-ckpt src/assets/weights/embedder_mobilenetv4_conv_medium.pt \
  --prototypes src/assets/weights/prototypes_mobilenetv4_conv_medium.npz \
  --ocr-onnx src/assets/weights/ocr_rec_fp32.onnx \
  --ocr-vocab src/assets/weights/ocr_vocab.txt \
  --fusion-json src/assets/weights/fusion_config.json \
  --item-db src/assets/database/item_database.json \
  --calib-images-dir src/proofreader/train/dataset/eval_cal \
  --calib-crops-dir src/proofreader/train/dataset/classification/images \
  --output-dir src/assets/release_v2

# 5. Evaluate accuracy, calibration, OCR CER/WER, and latency
python scripts/evaluate.py \
  --manifest src/proofreader/train/dataset/eval_test/annotations_val.jsonl \
  --devices tensorrt cuda cpu \
  --top-k 5
```

Run unit tests:

```bash
python -m unittest discover -s tests -v
```

## 🛠️ Tech Stack

- **Inference Runtime:** ONNX Runtime (`TensorrtExecutionProvider`, `CUDAExecutionProvider`, `CoreMLExecutionProvider`, `DmlExecutionProvider`, `OpenVINOExecutionProvider`, `CPUExecutionProvider`)
- **Detection:** YOLO26n (`640×640`)
- **Visual Metric Learning:** MobileNetV4-Conv-Medium (`timm`) + Sub-Center ArcFace (`K=2`) + Post-Hoc Temperature Scaling
- **Scene-Text Recognition:** PP-OCRv4-rec (`48×W`) with Masked Robux CTC Decoding & RapidFuzz Fusion
- **Image Processing & Distribution:** OpenCV (`opencv-python-headless`), NumPy, SciPy (calibration), Playwright (synthetic emulator)

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## 📜 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
