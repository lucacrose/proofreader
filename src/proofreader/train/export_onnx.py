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
from onnx import TensorProto, helper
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
    "Softmax",
    "LayerNormalization",
    "ReduceMean",
    "Pow",
    "Sqrt",
    "LpNormalization",
    "TopK",
    "NonMaxSuppression",
    "Range",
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


def _dedupe_node_names(model: onnx.ModelProto) -> onnx.ModelProto:
    seen: set[str] = set()
    for idx, node in enumerate(model.graph.node):
        if not node.name or node.name in seen:
            node.name = f"{node.op_type}_{idx}"
        seen.add(node.name)
    return model


def freeze_detector_spatial_dims(model: onnx.ModelProto, height: int = 640, width: int = 640) -> onnx.ModelProto:
    """Lock spatial height/width while preserving dynamic batch axis for GPU shape folding."""
    inp = model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    if len(dims) == 4:
        dims[2].ClearField("dim_param")
        dims[2].dim_value = height
        dims[3].ClearField("dim_param")
        dims[3].dim_value = width
    return model


def fold_uint8_nhwc_preproc(
    model: onnx.ModelProto,
    *,
    mean_rgb: tuple[float, float, float],
    std_rgb: tuple[float, float, float],
    bgr_to_rgb: bool = True,
    dynamic_hw: bool = False,
) -> onnx.ModelProto:
    """Prepend uint8 NHWC BGR -> normalized NCHW float32 preprocessing to an ONNX graph."""
    old_inp = model.graph.input[0]
    if old_inp.type.tensor_type.elem_type == TensorProto.UINT8:
        return model

    old_name = old_inp.name
    old_dims = old_inp.type.tensor_type.shape.dim
    b_dim: int | str = (
        old_dims[0].dim_param
        if old_dims[0].dim_param
        else (old_dims[0].dim_value if old_dims[0].dim_value > 0 else "batch")
    )
    if dynamic_hw:
        h_dim: int | str = old_dims[2].dim_value if old_dims[2].dim_value > 0 else (old_dims[2].dim_param or "height")
        w_dim: int | str = old_dims[3].dim_value if old_dims[3].dim_value > 0 else (old_dims[3].dim_param or "width")
        nhwc_shape: list[int | str] = [b_dim, h_dim, w_dim, 3]
    else:
        nhwc_shape = [b_dim, int(old_dims[2].dim_value), int(old_dims[3].dim_value), 3]

    inner_name = f"__nchw_float_{old_name}"
    for node in model.graph.node:
        for i, inp_n in enumerate(node.input):
            if inp_n == old_name:
                node.input[i] = inner_name

    if bgr_to_rgb:
        mean_arr = np.array([mean_rgb[2], mean_rgb[1], mean_rgb[0]], dtype=np.float32) * 255.0
        scale_arr = np.array(
            [1.0 / (255.0 * std_rgb[2]), 1.0 / (255.0 * std_rgb[1]), 1.0 / (255.0 * std_rgb[0])],
            dtype=np.float32,
        )
        perm_idx = helper.make_tensor("__bgr2rgb_idx", TensorProto.INT64, [3], [2, 1, 0])
    else:
        mean_arr = np.array(mean_rgb, dtype=np.float32) * 255.0
        scale_arr = np.array(
            [1.0 / (255.0 * std_rgb[0]), 1.0 / (255.0 * std_rgb[1]), 1.0 / (255.0 * std_rgb[2])],
            dtype=np.float32,
        )

    mean_init = helper.make_tensor("__preproc_mean", TensorProto.FLOAT, [1, 1, 1, 3], mean_arr.tolist())
    scale_init = helper.make_tensor("__preproc_scale", TensorProto.FLOAT, [1, 1, 1, 3], scale_arr.tolist())

    n_cast = helper.make_node("Cast", [old_name], ["__u8_f32"], to=TensorProto.FLOAT, name="__preproc_cast")
    n_sub = helper.make_node("Sub", ["__u8_f32", "__preproc_mean"], ["__preproc_sub_out"], name="__preproc_sub")
    n_mul = helper.make_node("Mul", ["__preproc_sub_out", "__preproc_scale"], ["__preproc_mul_out"], name="__preproc_mul")
    preproc_nodes = [n_cast, n_sub, n_mul]
    last = "__preproc_mul_out"
    inits = [mean_init, scale_init]
    if bgr_to_rgb:
        inits.append(perm_idx)
        preproc_nodes.append(
            helper.make_node("Gather", [last, "__bgr2rgb_idx"], ["__preproc_rgb"], axis=3, name="__preproc_rgb")
        )
        last = "__preproc_rgb"
    preproc_nodes.append(
        helper.make_node("Transpose", [last], [inner_name], perm=[0, 3, 1, 2], name="__preproc_nchw")
    )

    new_inp = helper.make_tensor_value_info(old_name, TensorProto.UINT8, nhwc_shape)
    model.graph.input.remove(old_inp)
    model.graph.input.insert(0, new_inp)
    for init in inits:
        model.graph.initializer.append(init)
    for idx, node in enumerate(preproc_nodes):
        model.graph.node.insert(idx, node)
    return _dedupe_node_names(model)


def fold_uint8_nhwc_file(
    src_path: Path,
    dst_path: Path,
    *,
    mean_rgb: tuple[float, float, float],
    std_rgb: tuple[float, float, float],
    bgr_to_rgb: bool = True,
    dynamic_hw: bool = False,
) -> Path:
    model = onnx.load(str(src_path))
    folded = fold_uint8_nhwc_preproc(
        model,
        mean_rgb=mean_rgb,
        std_rgb=std_rgb,
        bgr_to_rgb=bgr_to_rgb,
        dynamic_hw=dynamic_hw,
    )
    onnx.save(folded, str(dst_path))
    return dst_path


def convert_to_fp16(
    fp32_path: Path,
    fp16_path: Path,
    op_block_list: Optional[list[str]] = None,
) -> Path:
    model = onnx.load(str(fp32_path))
    fp16_model = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=op_block_list if op_block_list is not None else _FP16_BLOCK_OPS,
    )
    _dedupe_node_names(fp16_model)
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
    if exported.resolve() != out_fp32.resolve():
        exported.unlink(missing_ok=True)
    det_model = onnx.load(str(out_fp32))
    freeze_detector_spatial_dims(
        det_model, height=DETECTOR_INPUT_SIZE[1], width=DETECTOR_INPUT_SIZE[0]
    )
    onnx.save(det_model, str(out_fp32))
    _slim_onnx(out_fp32)
    return out_fp32


def export_embedder_onnx(ckpt_path: Path, out_fp32: Path) -> Path:
    out_fp32.parent.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    backbone_name = str(ckpt["backbone_name"])
    embedding_dim = int(ckpt["embedding_dim"])
    input_size = int(ckpt["input_size"])
    use_gem = bool(ckpt.get("use_gem", False))

    model = MetricEmbedder(
        backbone_name=backbone_name,
        embedding_dim=embedding_dim,
        input_size=input_size,
        pretrained=False,
        use_gem=use_gem,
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
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=exclude_nodes,
        per_channel=True,
    )
    return int8_path


def quantize_detector_qdq(
    fp32_path: Path, int8_path: Path, image_paths: Iterable[Path], max_samples: int = 128
) -> Path:
    """Export QDQ symmetric QInt8 detector ONNX for TensorRT INT8 Tensor Core fusion."""
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prep_path = int8_path.with_name(int8_path.stem + "_prep.onnx")
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True, auto_merge=True)
    model = onnx.shape_inference.infer_shapes(onnx.load(str(prep_path)))
    onnx.save(model, str(prep_path))
    input_name = model.graph.input[0].name
    tensors = _collect_detector_calib_tensors(image_paths, max_samples=max_samples)
    if not tensors:
        raise RuntimeError("No calibration images found for detector QDQ INT8 PTQ.")

    exclude_nodes = [
        node.name
        for node in model.graph.node
        if node.name
        and any(
            tag in node.name.lower()
            for tag in ("model.23", "model.22", "dfl", "cv2", "cv3", "one2one", "topk", "reducemax")
        )
    ]
    reader = _DictDataReader(input_name, tensors)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Entropy,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=exclude_nodes,
        per_channel=True,
        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            "QuantizeBias": False,
        },
    )
    prep_path.unlink(missing_ok=True)
    return int8_path


def quantize_embedder_qdq(
    fp32_path: Path,
    int8_path: Path,
    crop_paths: Iterable[Path],
    input_size: int,
    mean: np.ndarray,
    std: np.ndarray,
    max_samples: int = 256,
) -> Path:
    """Export QDQ symmetric QInt8 embedder ONNX for TensorRT INT8 Tensor Core fusion."""
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prep_path = int8_path.with_name(int8_path.stem + "_prep.onnx")
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True, auto_merge=True)
    model = onnx.shape_inference.infer_shapes(onnx.load(str(prep_path)))
    onnx.save(model, str(prep_path))
    input_name = model.graph.input[0].name
    tensors = _collect_embedder_calib_tensors(
        crop_paths, input_size=input_size, mean=mean, std=std, max_samples=max_samples
    )
    if not tensors:
        raise RuntimeError("No calibration crops found for embedder QDQ INT8 PTQ.")

    exclude_nodes = [
        node.name
        for node in model.graph.node
        if node.name
        and any(tag in node.name.lower() for tag in ("head", "gemm", "matmul", "lpnorm", "reducel2", "div"))
    ]
    reader = _DictDataReader(input_name, tensors)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Entropy,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=exclude_nodes,
        per_channel=True,
        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            "QuantizeBias": False,
        },
    )
    prep_path.unlink(missing_ok=True)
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
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=exclude_nodes,
        per_channel=True,
    )
    return int8_path


def quantize_detector_qdq(
    fp32_path: Path, int8_path: Path, image_paths: Iterable[Path], max_samples: int = 128
) -> Path:
    """Export QDQ symmetric QInt8 detector ONNX for TensorRT INT8 Tensor Core fusion."""
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prep_path = int8_path.with_name(int8_path.stem + "_prep.onnx")
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True, auto_merge=True)
    model = onnx.shape_inference.infer_shapes(onnx.load(str(prep_path)))
    onnx.save(model, str(prep_path))
    input_name = model.graph.input[0].name
    tensors = _collect_detector_calib_tensors(image_paths, max_samples=max_samples)
    if not tensors:
        raise RuntimeError("No calibration images found for detector QDQ INT8 PTQ.")

    exclude_nodes = [
        node.name
        for node in model.graph.node
        if node.name
        and any(
            tag in node.name.lower()
            for tag in ("model.23", "model.22", "dfl", "cv2", "cv3", "one2one", "topk", "reducemax")
        )
    ]
    reader = _DictDataReader(input_name, tensors)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Entropy,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=exclude_nodes,
        per_channel=True,
        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            "QuantizeBias": False,
        },
    )
    prep_path.unlink(missing_ok=True)
    return int8_path


def quantize_embedder_qdq(
    fp32_path: Path,
    int8_path: Path,
    crop_paths: Iterable[Path],
    input_size: int,
    mean: np.ndarray,
    std: np.ndarray,
    max_samples: int = 256,
) -> Path:
    """Export QDQ symmetric QInt8 embedder ONNX for TensorRT INT8 Tensor Core fusion."""
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prep_path = int8_path.with_name(int8_path.stem + "_prep.onnx")
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True, auto_merge=True)
    model = onnx.shape_inference.infer_shapes(onnx.load(str(prep_path)))
    onnx.save(model, str(prep_path))
    input_name = model.graph.input[0].name
    tensors = _collect_embedder_calib_tensors(
        crop_paths, input_size=input_size, mean=mean, std=std, max_samples=max_samples
    )
    if not tensors:
        raise RuntimeError("No calibration crops found for embedder QDQ INT8 PTQ.")

    exclude_nodes = [
        node.name
        for node in model.graph.node
        if node.name
        and any(tag in node.name.lower() for tag in ("head", "gemm", "matmul", "lpnorm", "reducel2", "div"))
    ]
    reader = _DictDataReader(input_name, tensors)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Entropy,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=exclude_nodes,
        per_channel=True,
        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            "QuantizeBias": False,
        },
    )
    prep_path.unlink(missing_ok=True)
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
    ocr_fp32_onnx: Optional[Path] = None,
    ocr_vocab_txt: Path,
    fusion_json: Path,
    item_db_json: Path,
    calib_images_dir: Path,
    calib_crops_dir: Path,
    output_dir: Path,
    version_tag: str = VERSION_TAG,
    base_url: str = BASE_URL,
    ocr_fp32_ckpt: Optional[Path] = None,
    ocr_qat_ckpt: Optional[Path] = None,
    ocr_calib_strips_dir: Optional[Path] = None,
    include_trt_int8: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_fp32 = output_dir / "_tmp_fp32"
    tmp_fp32.mkdir(parents=True, exist_ok=True)

    det_fp32 = export_detector_onnx(yolo_pt, tmp_fp32 / "detector_fp32.onnx")
    emb_fp32 = export_embedder_onnx(embedder_ckpt, tmp_fp32 / "embedder_fp32.onnx")
    ocr_fp32 = tmp_fp32 / "ocr_rec_fp32.onnx"
    ocr_qat_fp32: Optional[Path] = None
    if ocr_fp32_ckpt is not None:
        from proofreader.train.ocr_trainer import export_ocr_onnx, load_ocr_checkpoint

        export_ocr_onnx(load_ocr_checkpoint(ocr_fp32_ckpt), ocr_fp32)
        if ocr_qat_ckpt is not None:
            ocr_qat_fp32 = tmp_fp32 / "ocr_rec_qat_fp32.onnx"
            export_ocr_onnx(load_ocr_checkpoint(ocr_qat_ckpt), ocr_qat_fp32)
    elif ocr_fp32_onnx is not None:
        shutil.copy2(ocr_fp32_onnx, ocr_fp32)
    else:
        raise ValueError("Provide either ocr_fp32_ckpt or ocr_fp32_onnx to build_release_bundle.")

    proto_data = np.load(prototypes_npz, allow_pickle=False)
    input_size = int(proto_data["input_size"])
    mean = proto_data["mean"].astype(np.float32)
    std = proto_data["std"].astype(np.float32)
    emb_mean_rgb = (float(mean[0]), float(mean[1]), float(mean[2]))
    emb_std_rgb = (float(std[0]), float(std[1]), float(std[2]))

    # Fold uint8 NHWC preprocessing into FP16 graphs (and into quantized INT8 / CPU graphs after PTQ)
    det_fp32_u8 = fold_uint8_nhwc_file(
        det_fp32,
        tmp_fp32 / "detector_fp32_u8.onnx",
        mean_rgb=(0.0, 0.0, 0.0),
        std_rgb=(1.0, 1.0, 1.0),
        bgr_to_rgb=True,
        dynamic_hw=False,
    )
    emb_fp32_u8 = fold_uint8_nhwc_file(
        emb_fp32,
        tmp_fp32 / "embedder_fp32_u8.onnx",
        mean_rgb=emb_mean_rgb,
        std_rgb=emb_std_rgb,
        bgr_to_rgb=True,
        dynamic_hw=False,
    )
    ocr_fp32_u8 = fold_uint8_nhwc_file(
        ocr_fp32,
        tmp_fp32 / "ocr_rec_fp32_u8.onnx",
        mean_rgb=(0.5, 0.5, 0.5),
        std_rgb=(0.5, 0.5, 0.5),
        bgr_to_rgb=True,
        dynamic_hw=True,
    )

    det_fp16 = convert_to_fp16(
        det_fp32_u8,
        output_dir / "detector_fp16.onnx",
        op_block_list=["TopK", "Range", "NonMaxSuppression"],
    )
    emb_fp16 = convert_to_fp16(emb_fp32_u8, output_dir / "embedder_fp16.onnx")
    ocr_fp16 = convert_to_fp16(ocr_fp32_u8, output_dir / "ocr_rec_fp16.onnx")

    rng = random.Random(42)
    image_exts = {".png", ".jpg", ".jpeg", ".webp"}
    calib_imgs = sorted(
        p for p in calib_images_dir.rglob("*.*") if p.is_file() and p.suffix.lower() in image_exts
    )
    rng.shuffle(calib_imgs)
    calib_imgs = calib_imgs[:200]

    eval_stems: set[str] = set()
    dataset_root = calib_crops_dir.parent
    for split_name in ("eval_cal", "eval_test"):
        ann_file = dataset_root / split_name / "annotations_val.jsonl"
        if ann_file.exists():
            with open(ann_file, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    img_ref = row.get("image")
                    if img_ref:
                        eval_stems.add(Path(img_ref).stem)

    class_dirs = [d for d in sorted(calib_crops_dir.iterdir()) if d.is_dir()]
    rng.shuffle(class_dirs)
    calib_crops: list[Path] = []
    for cls_sub in class_dirs:
        crop_files = sorted(
            p
            for p in cls_sub.iterdir()
            if p.is_file()
            and p.suffix.lower() in image_exts
            and p.stem.rsplit("_", 1)[0] not in eval_stems
        )
        if crop_files:
            calib_crops.append(rng.choice(crop_files))
        if len(calib_crops) >= 512:
            break

    det_int8 = quantize_detector_int8(det_fp32, tmp_fp32 / "detector_int8_nchw.onnx", calib_imgs)
    det_int8 = fold_uint8_nhwc_file(
        det_int8,
        output_dir / "detector_int8.onnx",
        mean_rgb=(0.0, 0.0, 0.0),
        std_rgb=(1.0, 1.0, 1.0),
        bgr_to_rgb=True,
        dynamic_hw=False,
    )
    emb_int8 = quantize_embedder_int8(
        emb_fp32,
        tmp_fp32 / "embedder_int8_nchw.onnx",
        calib_crops,
        input_size=input_size,
        mean=mean,
        std=std,
    )
    emb_int8 = fold_uint8_nhwc_file(
        emb_int8,
        output_dir / "embedder_int8.onnx",
        mean_rgb=emb_mean_rgb,
        std_rgb=emb_std_rgb,
        bgr_to_rgb=True,
        dynamic_hw=False,
    )
    if ocr_fp32_ckpt is not None:
        from proofreader.train.ocr_trainer import quantize_ocr_int8 as quantize_domain_ocr_int8

        strip_paths: list[Path] = []
        if ocr_calib_strips_dir is not None and ocr_calib_strips_dir.exists():
            strip_paths = sorted(
                p for p in ocr_calib_strips_dir.rglob("*.*") if p.is_file() and p.suffix.lower() in image_exts
            )
            rng.shuffle(strip_paths)
            strip_paths = strip_paths[:512]
        ocr_int8_nchw = quantize_domain_ocr_int8(
            ocr_qat_fp32 or ocr_fp32,
            tmp_fp32 / "ocr_rec_int8_nchw.onnx",
            strip_paths,
            max_samples=512,
        )
        ocr_cpu = fold_uint8_nhwc_file(
            ocr_int8_nchw,
            output_dir / "ocr_rec_int8.onnx",
            mean_rgb=(0.5, 0.5, 0.5),
            std_rgb=(0.5, 0.5, 0.5),
            bgr_to_rgb=True,
            dynamic_hw=True,
        )
        stale_fp32_ocr = output_dir / "ocr_rec_fp32.onnx"
        if stale_fp32_ocr.exists():
            stale_fp32_ocr.unlink()
    else:
        # Keep recognition-only PP-OCRv4-rec in FP32 (~7.7 MB) on CPU to preserve CTC character & Robux accuracy
        ocr_cpu = shutil.copy2(ocr_fp32_u8, output_dir / "ocr_rec_fp32.onnx")

    # Copy shared files
    shutil.copy2(prototypes_npz, output_dir / "prototypes.npz")
    shutil.copy2(fusion_json, output_dir / "fusion_config.json")
    shutil.copy2(ocr_vocab_txt, output_dir / "ocr_vocab.txt")
    shutil.copy2(item_db_json, output_dir / "item_database.json")

    release_base_url = f"{base_url}/releases/download/{version_tag}"

    def _entry(path: Path, input_name: Optional[str] = None, input_layout: Optional[str] = None) -> dict[str, Any]:
        item: dict[str, Any] = {
            "filename": path.name,
            "url": f"{release_base_url}/{path.name}",
            "size": path.stat().st_size,
            "sha256": compute_sha256(path),
        }
        if input_name is not None:
            item["input_name"] = input_name
        if input_layout is not None:
            item["input_layout"] = input_layout
        return item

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
                "detector": _entry(det_fp16, input_name="images", input_layout="nhwc_uint8"),
                "embedder": _entry(emb_fp16, input_name="images", input_layout="nhwc_uint8"),
                "ocr_rec": _entry(ocr_fp16, input_name="x", input_layout="nhwc_uint8"),
            },
            "int8": {
                "detector": _entry(det_int8, input_name="images", input_layout="nhwc_uint8"),
                "embedder": _entry(emb_int8, input_name="images", input_layout="nhwc_uint8"),
                "ocr_rec": _entry(Path(ocr_cpu), input_name="x", input_layout="nhwc_uint8"),
            },
        },
    }

    if include_trt_int8:
        det_trt_qdq = quantize_detector_qdq(det_fp32, tmp_fp32 / "detector_trt_qdq_nchw.onnx", calib_imgs)
        det_trt_int8 = fold_uint8_nhwc_file(
            det_trt_qdq,
            output_dir / "detector_trt_int8.onnx",
            mean_rgb=(0.0, 0.0, 0.0),
            std_rgb=(1.0, 1.0, 1.0),
            bgr_to_rgb=True,
            dynamic_hw=False,
        )
        emb_trt_qdq = quantize_embedder_qdq(
            emb_fp32,
            tmp_fp32 / "embedder_trt_qdq_nchw.onnx",
            calib_crops,
            input_size=input_size,
            mean=mean,
            std=std,
        )
        emb_trt_int8 = fold_uint8_nhwc_file(
            emb_trt_qdq,
            output_dir / "embedder_trt_int8.onnx",
            mean_rgb=emb_mean_rgb,
            std_rgb=emb_std_rgb,
            bgr_to_rgb=True,
            dynamic_hw=False,
        )
        # Keep OCR recognition in FP16 on TensorRT to preserve CTC logit fidelity
        manifest["bundles"]["trt_int8"] = {
            "detector": _entry(det_trt_int8, input_name="images", input_layout="nhwc_uint8"),
            "embedder": _entry(emb_trt_int8, input_name="images", input_layout="nhwc_uint8"),
            "ocr_rec": _entry(ocr_fp16, input_name="x", input_layout="nhwc_uint8"),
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
    parser.add_argument("--ocr-onnx", type=Path, default=None)
    parser.add_argument("--ocr-fp32-ckpt", type=Path, default=None)
    parser.add_argument("--ocr-qat-ckpt", type=Path, default=None)
    parser.add_argument("--ocr-calib-dir", type=Path, default=None)
    parser.add_argument("--ocr-vocab", type=Path, required=True)
    parser.add_argument("--fusion-json", type=Path, required=True)
    parser.add_argument("--item-db", type=Path, required=True)
    parser.add_argument("--calib-images-dir", type=Path, required=True)
    parser.add_argument("--calib-crops-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-trt-int8", action="store_true")
    args = parser.parse_args()

    build_release_bundle(
        yolo_pt=args.yolo_pt,
        embedder_ckpt=args.embedder_ckpt,
        prototypes_npz=args.prototypes,
        ocr_fp32_onnx=args.ocr_onnx,
        ocr_fp32_ckpt=args.ocr_fp32_ckpt,
        ocr_qat_ckpt=args.ocr_qat_ckpt,
        ocr_calib_strips_dir=args.ocr_calib_dir,
        ocr_vocab_txt=args.ocr_vocab,
        fusion_json=args.fusion_json,
        item_db_json=args.item_db,
        calib_images_dir=args.calib_images_dir,
        calib_crops_dir=args.calib_crops_dir,
        output_dir=args.output_dir,
        include_trt_int8=args.include_trt_int8,
    )


if __name__ == "__main__":
    main()
