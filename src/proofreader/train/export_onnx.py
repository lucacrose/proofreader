from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Iterable, Optional

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.transformers import float16
import torch

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from proofreader.assets import compute_sha256
from proofreader.config import BASE_URL, DETECTOR_INPUT_SIZE, OCR_INPUT_HEIGHT, VERSION_TAG
from proofreader.pipeline.detector import _letterbox
from proofreader.train.embedder_trainer import MetricEmbedder

_FP16_BLOCK_OPS = [
    "ArrayFeatureExtractor",
    "Binarizer",
    "CastMap",
    "CategoryMapper",
    "DictVectorizer",
    "FeatureVectorizer",
    "Imputer",
    "LabelEncoder",
    "LinearClassifier",
    "LinearRegressor",
    "Normalizer",
    "OneHotEncoder",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "SVMClassifier",
    "SVMRegressor",
    "Scaler",
    "TreeEnsembleClassifier",
    "TreeEnsembleRegressor",
    "ZipMap",
    "NonMaxSuppression",
    "TopK",
    "RoiAlign",
    "Resize",
    "Range",
    "CumSum",
    "Min",
    "Max",
    "ReduceMean",
    "ReduceSum",
    "ReduceL2",
    "LpNormalization",
    "Softmax",
    "LayerNormalization",
    "Sigmoid",
]


class _DictDataReader(CalibrationDataReader):
    def __init__(self, input_name: str, tensors: list[np.ndarray]):
        self.input_name = input_name
        self.tensors = tensors
        self._idx = 0

    def get_next(self) -> Optional[dict[str, np.ndarray]]:
        if self._idx >= len(self.tensors):
            return None
        val = self.tensors[self._idx]
        self._idx += 1
        return {self.input_name: val}

    def rewind(self) -> None:
        self._idx = 0


def _slim_onnx(model_path: Path) -> None:
    try:
        import onnxslim
        slimmed = onnxslim.slim(str(model_path))
        onnx.save(slimmed, str(model_path))
    except Exception as exc:
        print(f"Warning: onnxslim failed on {model_path.name} ({exc}); keeping raw ONNX.")


def convert_to_fp16(fp32_path: Path, fp16_path: Path) -> Path:
    model = onnx.load(str(fp32_path))
    fp16_model = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=_FP16_BLOCK_OPS,
    )
    onnx.save(fp16_model, str(fp16_path))
    return fp16_path


def export_detector_onnx(yolo_pt: Path, out_fp32: Path) -> Path:
    from ultralytics import YOLO

    out_fp32.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(yolo_pt))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=DETECTOR_INPUT_SIZE[0],
            opset=17,
            simplify=True,
            dynamic=True,
        )
    )
    shutil.copy2(exported, out_fp32)
    _slim_onnx(out_fp32)
    return out_fp32


def export_embedder_onnx(ckpt_path: Path, out_fp32: Path) -> Path:
    out_fp32.parent.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    backbone_name = str(ckpt["backbone_name"])
    embedding_dim = int(ckpt["embedding_dim"])
    input_size = int(ckpt["input_size"])

    model = MetricEmbedder(
        backbone_name=backbone_name,
        embedding_dim=embedding_dim,
        input_size=input_size,
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(out_fp32),
        input_names=["images"],
        output_names=["embeddings"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
        dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
    )
    _slim_onnx(out_fp32)
    return out_fp32


def _collect_detector_calib_tensors(
    image_paths: Iterable[Path], max_samples: int = 200
) -> list[np.ndarray]:
    tensors: list[np.ndarray] = []
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        padded, _, _ = _letterbox(img, DETECTOR_INPUT_SIZE)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        tensors.append(np.ascontiguousarray(chw[np.newaxis, ...]))
        if len(tensors) >= max_samples:
            break
    return tensors


def _collect_embedder_calib_tensors(
    crop_paths: Iterable[Path],
    input_size: int,
    mean: np.ndarray,
    std: np.ndarray,
    max_samples: int = 512,
) -> list[np.ndarray]:
    tensors: list[np.ndarray] = []
    mean_r = mean.reshape(1, 1, 3)
    std_r = std.reshape(1, 1, 3)
    for p in crop_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        resized = cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normed = (rgb - mean_r) / std_r
        chw = np.transpose(normed, (2, 0, 1)).astype(np.float32)
        tensors.append(np.ascontiguousarray(chw[np.newaxis, ...]))
        if len(tensors) >= max_samples:
            break
    return tensors


def quantize_detector_int8(
    fp32_path: Path, int8_path: Path, image_paths: Iterable[Path], max_samples: int = 200
) -> Path:
    model = onnx.load(str(fp32_path))
    input_name = model.graph.input[0].name
    tensors = _collect_detector_calib_tensors(image_paths, max_samples=max_samples)
    if not tensors:
        raise RuntimeError("No calibration images found for detector INT8 PTQ.")

    # Protect final YOLO detection/decoding head nodes in FP32 to preserve box coordinates
    exclude_nodes = [
        node.name
        for node in model.graph.node
        if node.name and any(tag in node.name.lower() for tag in ("model.23", "model.22", "dfl", "cv2", "cv3", "one2one", "topk"))
    ]
    reader = _DictDataReader(input_name, tensors)
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=exclude_nodes,
        per_channel=True,
    )
    return int8_path


def quantize_embedder_int8(
    fp32_path: Path,
    int8_path: Path,
    crop_paths: Iterable[Path],
    input_size: int,
    mean: np.ndarray,
    std: np.ndarray,
    max_samples: int = 512,
) -> Path:
    model = onnx.load(str(fp32_path))
    input_name = model.graph.input[0].name
    tensors = _collect_embedder_calib_tensors(
        crop_paths, input_size=input_size, mean=mean, std=std, max_samples=max_samples
    )
    if not tensors:
        raise RuntimeError("No calibration crops found for embedder INT8 PTQ.")

    # Protect final projection head & L2-normalization nodes in FP32 (Section 4.2)
    exclude_nodes = [
        node.name
        for node in model.graph.node
        if node.name and any(tag in node.name.lower() for tag in ("head", "gemm", "matmul", "lpnorm", "reducel2", "div"))
    ]
    reader = _DictDataReader(input_name, tensors)
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=exclude_nodes,
        per_channel=True,
    )
    return int8_path


def quantize_ocr_int8(fp32_path: Path, int8_path: Path, synth_texts: list[str] | None = None) -> Path:
    model = onnx.load(str(fp32_path))
    input_name = model.graph.input[0].name
    texts = synth_texts or [
        "Domino Crown",
        "Clockwork Shades",
        "Valkyrie Helm",
        "3,776,089",
        "125,000",
        "187",
        "Dark Northern Conqueror",
        "Sparkle Time Fedora",
    ]
    tensors: list[np.ndarray] = []
    for idx in range(64):
        txt = texts[idx % len(texts)]
        bg = 30 if idx % 2 == 0 else 235
        fg = 235 if idx % 2 == 0 else 30
        canvas = np.full((OCR_INPUT_HEIGHT, 256, 3), bg, dtype=np.uint8)
        cv2.putText(canvas, txt, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (fg, fg, fg), 2, cv2.LINE_AA)
        normed = (canvas.astype(np.float32) / 255.0 - 0.5) / 0.5
        chw = np.transpose(normed, (2, 0, 1)).astype(np.float32)
        tensors.append(np.ascontiguousarray(chw[np.newaxis, ...]))

    reader = _DictDataReader(input_name, tensors)
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv"],
        per_channel=True,
    )
    return int8_path


def build_release_bundle(
    *,
    yolo_pt: Path,
    embedder_ckpt: Path,
    prototypes_npz: Path,
    ocr_fp32_onnx: Path,
    ocr_vocab_txt: Path,
    fusion_json: Path,
    item_db_json: Path,
    calib_images_dir: Path,
    calib_crops_dir: Path,
    output_dir: Path,
    version_tag: str = VERSION_TAG,
    base_url: str = BASE_URL,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_fp32 = output_dir / "_tmp_fp32"
    tmp_fp32.mkdir(parents=True, exist_ok=True)

    det_fp32 = export_detector_onnx(yolo_pt, tmp_fp32 / "detector_fp32.onnx")
    emb_fp32 = export_embedder_onnx(embedder_ckpt, tmp_fp32 / "embedder_fp32.onnx")
    ocr_fp32 = tmp_fp32 / "ocr_rec_fp32.onnx"
    shutil.copy2(ocr_fp32_onnx, ocr_fp32)

    det_fp16 = convert_to_fp16(det_fp32, output_dir / "detector_fp16.onnx")
    emb_fp16 = convert_to_fp16(emb_fp32, output_dir / "embedder_fp16.onnx")
    ocr_fp16 = convert_to_fp16(ocr_fp32, output_dir / "ocr_rec_fp16.onnx")

    proto_data = np.load(prototypes_npz, allow_pickle=False)
    input_size = int(proto_data["input_size"])
    mean = proto_data["mean"].astype(np.float32)
    std = proto_data["std"].astype(np.float32)

    rng = random.Random(42)
    image_exts = {".png", ".jpg", ".jpeg", ".webp"}
    calib_imgs = sorted(
        p for p in calib_images_dir.rglob("*.*") if p.is_file() and p.suffix.lower() in image_exts
    )
    rng.shuffle(calib_imgs)
    calib_imgs = calib_imgs[:200]

    class_dirs = [d for d in sorted(calib_crops_dir.iterdir()) if d.is_dir()]
    rng.shuffle(class_dirs)
    calib_crops: list[Path] = []
    for cls_sub in class_dirs:
        crop_files = sorted(
            p for p in cls_sub.iterdir() if p.is_file() and p.suffix.lower() in image_exts
        )
        if crop_files:
            calib_crops.append(rng.choice(crop_files))
        if len(calib_crops) >= 512:
            break

    det_int8 = quantize_detector_int8(det_fp32, output_dir / "detector_int8.onnx", calib_imgs)
    emb_int8 = quantize_embedder_int8(
        emb_fp32,
        output_dir / "embedder_int8.onnx",
        calib_crops,
        input_size=input_size,
        mean=mean,
        std=std,
    )
    # Keep recognition-only PP-OCRv4-rec in FP32 (~7.7 MB) on CPU to preserve CTC character & Robux accuracy
    ocr_cpu = shutil.copy2(ocr_fp32, output_dir / "ocr_rec_fp32.onnx")

    # Copy shared files
    shutil.copy2(prototypes_npz, output_dir / "prototypes.npz")
    shutil.copy2(fusion_json, output_dir / "fusion_config.json")
    shutil.copy2(ocr_vocab_txt, output_dir / "ocr_vocab.txt")
    shutil.copy2(item_db_json, output_dir / "item_database.json")

    release_base_url = f"{base_url}/releases/download/{version_tag}"

    def _entry(path: Path) -> dict[str, Any]:
        return {
            "filename": path.name,
            "url": f"{release_base_url}/{path.name}",
            "size": path.stat().st_size,
            "sha256": compute_sha256(path),
        }

    manifest = {
        "version": version_tag.lstrip("v"),
        "version_tag": version_tag,
        "base_url": release_base_url,
        "shared": {
            "prototypes.npz": _entry(output_dir / "prototypes.npz"),
            "fusion_config.json": _entry(output_dir / "fusion_config.json"),
            "ocr_vocab.txt": _entry(output_dir / "ocr_vocab.txt"),
            "item_database.json": _entry(output_dir / "item_database.json"),
        },
        "bundles": {
            "fp16": {
                "detector": _entry(det_fp16),
                "embedder": _entry(emb_fp16),
                "ocr_rec": _entry(ocr_fp16),
            },
            "int8": {
                "detector": _entry(det_int8),
                "embedder": _entry(emb_int8),
                "ocr_rec": _entry(Path(ocr_cpu)),
            },
        },
    }

    shutil.rmtree(tmp_fp32, ignore_errors=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built release bundle & manifest at {manifest_path}")
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description="Export FP16 & INT8 ONNX release bundle and manifest.")
    parser.add_argument("--yolo-pt", type=Path, required=True)
    parser.add_argument("--embedder-ckpt", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--ocr-onnx", type=Path, required=True)
    parser.add_argument("--ocr-vocab", type=Path, required=True)
    parser.add_argument("--fusion-json", type=Path, required=True)
    parser.add_argument("--item-db", type=Path, required=True)
    parser.add_argument("--calib-images-dir", type=Path, required=True)
    parser.add_argument("--calib-crops-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    build_release_bundle(
        yolo_pt=args.yolo_pt,
        embedder_ckpt=args.embedder_ckpt,
        prototypes_npz=args.prototypes,
        ocr_fp32_onnx=args.ocr_onnx,
        ocr_vocab_txt=args.ocr_vocab,
        fusion_json=args.fusion_json,
        item_db_json=args.item_db,
        calib_images_dir=args.calib_images_dir,
        calib_crops_dir=args.calib_crops_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
