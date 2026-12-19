# Proofreader 🔍

A cross-platform, PyTorch-free ONNX Runtime vision and scene-text engine for reading Roblox trade screenshots.

[![PyPI](https://img.shields.io/pypi/v/rbx-proofreader?color=blue&label=PyPI)](https://pypi.org/project/rbx-proofreader/)
[![Downloads](https://static.pepy.tech/badge/rbx-proofreader)](https://pepy.tech/project/rbx-proofreader)
[![Python](https://img.shields.io/pypi/pyversions/rbx-proofreader?logo=python&logoColor=white&color=blue)](https://pypi.org/project/rbx-proofreader/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Build Status](https://github.com/lucacrose/proofreader/actions/workflows/build.yml/badge.svg)](https://github.com/lucacrose/proofreader/actions)
[![Runtime](https://img.shields.io/badge/runtime-ONNX%20Runtime-blueviolet)](https://onnxruntime.ai/)
[![YOLO26](https://img.shields.io/badge/model-YOLO26-blueviolet)](https://github.com/ultralytics/ultralytics)

Proofreader converts unstructured Roblox trade screenshots ("proofs") into typed, calibrated Python predictions (`TradePrediction`) or v1-compatible dictionaries. Version 2.0 replaces PyTorch, `transformers`, `ultralytics`, and `easyocr` at inference time with unified **ONNX Runtime** execution across **YOLO26n** UI detection, a compact **MobileNetV4-Conv-Small** (`160×160` GeM) metric embedder trained with `K=3` Sub-Center ArcFace prototypes, and **RobloxSVTR** domain scene-text recognition (`FP16` GPU / `QOperator INT8` CPU).

## Why Proofreader?

Roblox trade screenshots vary widely across light/dark UI themes, desktop/mobile viewports, Discord JPEG/WebP compression, and browser extensions. Manual verification is slow and error-prone. Proofreader automates parsing in milliseconds while providing calibrated confidence scores, Top-K alternatives, bounding boxes, and stage-by-stage timing diagnostics.

## Example

![Example](https://github.com/lucacrose/proofreader/raw/main/docs/assets/example.png)

## ⚡ Performance (v2.0 vs v1.2 Baseline)

Evaluated on an **RTX 5070** GPU and host CPU against the held-out adversarial `eval_test` benchmark ($n=250$ synthetic trade screenshots covering $581$ item cards and $500$ trade sides across 720p–4K desktop/mobile viewports, Discord WebP/JPEG recompression, color shifts, one-sided trades, and occluded cards).

### Accuracy & Calibration (`eval_test`, $n=250$ / $581$ items)

| Pipeline / Provider | Bundle | mAP@50 | mAP@50:95 | Top-1 (All / Matched) | Top-3 | 90%-Cov Acc | ECE (15-bin) | AUROC | Robux Exact | Trade Exact Match | Item-Set F1 | Fast-Path Rate |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1.2 Baseline (`pytorch:cuda`) | PyTorch + EasyOCR | 0.9050 | 0.7783 | 72.12% / — | 72.63% | 80.11% | 0.2312 | **0.9986** | 88.0% | 50.0% | 78.69% | 19.83% |
| **v2.0 TensorRT (`TensorrtExecutionProvider`)** | FP16 (~24.3 MB) | **0.9888** | **0.9050** | **94.66%** / **98.92%** | **95.52%** | **100.0%** | 0.0197 | 0.9876 | **96.2%** | **80.4%** | **96.24%** | **81.85%** |
| v2.0 CUDA (`CUDAExecutionProvider`) | FP16 (~24.3 MB) | **0.9889** | 0.9048 | 94.49% / 98.74% | **95.52%** | **100.0%** | **0.0190** | 0.9888 | **96.2%** | 80.0% | 96.06% | **81.85%** |
| v2.0 CPU (`CPUExecutionProvider`) | QOperator INT8 (~23.0 MB) | 0.9804 | 0.8994 | 94.49% / 98.56% | **95.52%** | **100.0%** | 0.0203 | **0.9893** | **96.2%** | 78.4% | 95.73% | 80.21% |

<details>
<summary>Visibility breakdown on <code>eval_test</code> (TensorRT FP16): 98.21% Top-1 / 99.11% Top-3 on identifiable items</summary>

Of the $581$ item cards in `eval_test`, $21$ were generated with both the thumbnail and item name simultaneously occluded (`0.0%` identifiable signal). Across the remaining $560$ identifiable cards (deterministic across warmed and unwarmed runs on the same cached engine):

| Visibility Regime | Cards | Top-1 | Top-3 |
|:---|---:|---:|---:|
| Thumbnail visible & name visible | 376 | **100.00%** | **100.00%** |
| Name hidden, thumbnail visible | 87 | **100.00%** | **100.00%** |
| Thumbnail hidden, name visible (OCR rescue) | 97 | **89.69%** | **94.85%** |
| **All identifiable items** | **560** | **98.21%** | **99.11%** |

</details>

### End-to-End Latency (`eval_test`, $n=250$, 3-image warmup)

| Provider | P50 Total | P95 Total | P99 Total | Mean Total | Median Stage Breakdown (`detect` / `embed` / `ocr`) | Warm `example.png` Median | Batch & Stream Throughput |
|:---|---:|---:|---:|---:|:---|---:|:---|
| **TensorRT FP16 (`TensorrtExecutionProvider`)** | **10.40 ms** | **19.15 ms** | **23.94 ms** | **10.66 ms** | `2.51` / `1.52` / `1.23` ms | **17.55 ms** | `b=16`: **`4.48 ms`/img**; `analyze_stream`: **`3.33 ms`/img (`299.9 ips`)** |
| CUDA FP16 (`CUDAExecutionProvider`) | 12.63 ms | 23.52 ms | 28.47 ms | 12.54 ms | `2.08` / `2.40` / `3.37` ms | 20.50 ms | `b=16`: `6.97 ms`/img; `analyze_stream`: `4.88 ms`/img (`204.9 ips`) |
| CPU INT8 (`CPUExecutionProvider`) | 53.85 ms | 93.92 ms | 107.07 ms | 56.86 ms | `28.11` / `3.65` / `6.29` ms | 71.43 ms | — |
| v1.2 Baseline (`pytorch:cuda`) | 45.39 ms | 104.12 ms | 134.18 ms | 49.84 ms | `10.95` / `6.07` / `16.96` ms | — | — |

> [!NOTE]
> `eval_test` is an adversarial synthetic stress split designed for v2.0 regression testing (and differs from the private v1.2 real-world screenshot sample); calibration metrics (`ece_15`, `brier_score`, `auroc`, `risk_coverage`) are measured strictly on detected & matched items (`556` on TensorRT and CUDA, `557` on CPU, after suppressing thumb-less `unresolved` boxes), with each provider evaluated in a clean isolated process. `CoreMLExecutionProvider`, `DmlExecutionProvider`, and `OpenVINOExecutionProvider` (with explicit `device_type`, `num_of_threads`, and `cache_dir` options) are wired in `RuntimeBackend` and `pyproject.toml`, but were not benchmarked natively on the Windows/RTX 5070 test host. On CUDA without pre-warmed TensorRT engines, `CUDAExecutionProvider` starts in `~0.88s` (`warmup=False` with `cudnn_search="HEURISTIC"`; first call incurs one-time GPU PTX JIT on RTX 5070 / `sm_120`), while `warmup=True` enables `cudnn_search="EXHAUSTIVE"` for faster steady-state kernels. TensorRT incurs a one-time engine compilation pass stored in the cache directory. An optional `--include-trt-int8` QDQ exporter is available in `export_onnx.py`; `release_v2` keeps FP16 on TensorRT because QDQ INT8 regressed `Visible-Thumb Top-1` (`99.14%`) and throughput (`3.71 ms/img`) against FP16 (`100.00%`, `3.33 ms/img`).

## ✨ Key Features

- **Zero Heavy Runtime Dependencies:** Runtime installs require only one `onnxruntime*` backend extra plus `numpy`, `opencv-python-headless`, `rapidfuzz`, `requests`, and `platformdirs`—no PyTorch, CUDA toolkit bloat in CPU installs, Transformers, Ultralytics, or EasyOCR.
- **~24 MB Asset Footprint:** Automatically downloads and SHA-256-verifies only the ONNX bundle matching your active provider (`19.96 MB` FP16 ONNX + `4.30 MB` shared assets = `24.25 MB`; `18.75 MB` `QOperator` CPU INT8 ONNX + `4.30 MB` shared assets = `23.04 MB`) via `manifest.json`, with atomic file caching and automatic FP16-to-INT8 downgrade if a GPU provider falls back to CPU.
- **Visual Fast-Path + OCR Fallback:** High-confidence 3-subcenter temperature-calibrated visual matches skip OCR (`81.85%` fast-path hit rate across matched items on `eval_test`), while occluded or ambiguous cards trigger width-bucketed **RobloxSVTR** recognition with joint 2-line `_CatalogTrie` CTC beam search, duplicate-price strip suppression, confidence-gated 2-scale Robux TTA, and 7-feature multimodal fusion.
- **Typed Predictions, Streaming & Confidence Calibration:** Every predicted item includes calibrated Top-K candidates, decision provenance (`DecisionSource`), visual margin, raw OCR text/confidence (plus unmasked character probabilities on Robux digits), and per-stage timings + active provider reporting (`TradeEngine.providers`). `TradeEngine.analyze_stream()` overlaps CPU image decode/letterbox with GPU inference for sustained `~300 ips` TensorRT throughput.
- **Layout-Invariant Resolution:** Correctly handles incoming/outgoing headers, single-sided trades, arbitrary screen resolutions (720p–4K/mobile), Robux detection deduplication, and multi-line wrapped item names.

## 💻 Quick Start

### Installation

Choose the single ONNX Runtime extra matching your hardware (all four `onnxruntime*` packages share the `onnxruntime` module namespace—install only one per environment):

```bash
# CPU / macOS CoreML
pip install "rbx-proofreader[cpu]"

# NVIDIA GPU (TensorRT / CUDA)
pip install "rbx-proofreader[cuda]"

# Windows AMD / Intel / NVIDIA GPUs via DirectML
pip install "rbx-proofreader[directml]"

# Intel CPUs / integrated GPUs via OpenVINO
pip install "rbx-proofreader[openvino]"
```

If switching from CPU to GPU in an existing environment, uninstall `onnxruntime` first (`pip uninstall -y onnxruntime`) before installing `rbx-proofreader[cuda]`.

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

# Double-buffered async prefetch stream for high-throughput queues / datasets
for pred in engine.analyze_stream(image_paths, batch_size=16):
    print(pred.outgoing.robux_value, pred.incoming.robux_value)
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

1. **Detection (`ONNXDetector`):** Single batched forward pass with `YOLO26n` (`640×640` NHWC `uint8` letterboxed, static `640×640` end-to-end NMS, CUDA Graph + persistent `IOBindingSession` reuse on CUDA EP, direct `session.run` on TensorRT) detecting `item_card`, `item_thumb`, `item_name`, `robux_line`, `robux_value`, `outgoing_header`, and `incoming_header`.
2. **Spatial Resolution (`SpatialResolver`):** Splits trade sides via confidence-suppressed headers (`header_incoming` / `header_outgoing`) or guarded scale-relative card gap heuristics (`gap_heuristic`), admits sub-threshold intra-panel detections (`>= 0.12`) plus strict B4 grid-prior card slots (`>= 0.04` with interior gap or `>= 0.03` child support), assigns names/thumbnails 1-to-1 by `IoA × confidence`, recovers orphan `item_name` and missing card ROIs without fabricating thumbnails on text-only cards, deduplicates overlapping Robux predictions, and sorts rows in scale-invariant grid order.
3. **Metric Embedding (`VisualEmbedder`):** Encodes detected thumbnails in one NHWC `uint8` ONNX batch through `MobileNetV4-Conv-Small` (`160×160` with static `p=2` RMS-GeM pooling), scoring L2-normalized `256`-d embeddings against `K=3` (dark / light / UI-occluded) subcenter prototypes for all 2,671 catalog items with post-hoc temperature scaling (`T* = 0.826`).
4. **Fast-Path & Scene-Text Recognition (`ONNXTextRecognizer`):** Cards passing the calibrated fast-path gate (`prob >= 0.97`, `cosine >= 0.70`, `margin >= 0.20`) skip OCR; remaining item names (split via color-gradient `p82` projection) and Robux crops (with confidence-gated 2-scale TTA + optional left coin guard) run with Y-channel YCrCb contrast stretching through `RobloxSVTR` v6 (`48×W` stride-2 CNN+SVTR backbone, QAT-refined) using vectorized `O(k)` joint 2-line `_CatalogTrie` CTC beam search and blank-skipping grammar-constrained Robux decoding.
5. **Multimodal Fusion (`MultimodalFusion`):** Calibrated 7-feature logistic fusion (`log P_vis`, visual cosine, visual margin, OCR similarity, prefix similarity, beam exact probability, and synthetic-thumbnail discount) with a synthetic blank-thumbnail guard and OOD confidence scaling gate.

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

# 3. Fit temperature scaling T*, fast-path thresholds, and 7-feature fusion weights
python -m proofreader.train.calibrate \
  --manifest src/proofreader/train/dataset/eval_cal/annotations_val.jsonl \
  --detector-onnx src/assets/release_v2/detector_fp16.onnx \
  --embedder-onnx src/assets/release_v2/embedder_fp16.onnx \
  --prototypes src/assets/weights/prototypes_mobilenetv4_conv_small_160_gem_occ3.npz \
  --ocr-onnx src/assets/release_v2/ocr_rec_fp16.onnx \
  --ocr-vocab src/assets/weights/ocr_vocab.txt \
  --item-db src/assets/item_database.json \
  --output-fusion-json src/assets/weights/fusion_config_mobilenetv4_conv_small_160.json

# 4. Export FP16 & QOperator INT8 ONNX bundles + manifest.json
python -m proofreader.train.export_onnx \
  --yolo-pt src/assets/weights/yolo_v2.pt \
  --embedder-ckpt src/assets/weights/embedder_mobilenetv4_conv_small_160_gem_occ3.pt \
  --prototypes src/assets/weights/prototypes_mobilenetv4_conv_small_160_gem_occ3.npz \
  --ocr-fp32-ckpt src/assets/weights/ocr_svtr_v6_qat.pt \
  --ocr-qat-ckpt src/assets/weights/ocr_svtr_v6_qat.pt \
  --ocr-vocab src/assets/weights/ocr_vocab.txt \
  --fusion-json src/assets/weights/fusion_config_mobilenetv4_conv_small_160.json \
  --item-db src/assets/item_database.json \
  --calib-images-dir src/proofreader/train/dataset/train/images \
  --calib-crops-dir src/proofreader/train/dataset/classification \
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
- **Visual Metric Learning:** MobileNetV4-Conv-Small (`timm`, `160×160` GeM) + Sub-Center ArcFace (`K=3`) + Post-Hoc Temperature Scaling
- **Scene-Text Recognition:** RobloxSVTR (`48×W` stride-2 CNN+SVTR, FP32/QAT -> FP16/`QOperator` INT8) with CatalogTrie CTC Beam Search & 7-Feature RapidFuzz Fusion
- **Image Processing & Distribution:** OpenCV (`opencv-python-headless`), NumPy, SciPy (calibration), Playwright (synthetic emulator)

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## 📜 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
