from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..config import CLASS_NAMES, DEFAULT_CONF_THRESHOLD, DEFAULT_NMS_IOU_THRESHOLD, DETECTOR_INPUT_SIZE
from ..runtime.backend import IOBindingSession, RuntimeBackend
from ..schema import Detection


def _letterbox(
    image: np.ndarray,
    new_shape: tuple[int, int] = DETECTOR_INPUT_SIZE,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = image.shape[:2]
    target_w, target_h = new_shape
    scale = min(target_w / max(1, w), target_h / max(1, h))
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0

    if (w, h) != (new_w, new_h):
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    # Guarantee exact output shape even on odd rounding
    if padded.shape[0] != target_h or padded.shape[1] != target_w:
        padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return padded, scale, (left, top)


class ONNXDetector:
    """ONNX Runtime wrapper for YOLO26n layout detection."""

    def __init__(
        self,
        model_path: Path,
        backend: RuntimeBackend,
        class_names: Optional[dict[int, str]] = None,
        nms_iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD,
        input_name: str = "images",
        input_layout: Optional[str] = None,
    ):
        det_w, det_h = DETECTOR_INPUT_SIZE
        self.session, self.provider = backend.create_session(
            model_path,
            trt_shape_profile=((1, 3, det_h, det_w), (4, 3, det_h, det_w), (16, 3, det_h, det_w)),
            trt_input_name=input_name,
            trt_input_layout=input_layout,
        )
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.is_nhwc_uint8 = "uint8" in self.input_meta.type
        if self.is_nhwc_uint8:
            self.input_dtype = np.uint8
        elif "float16" in self.input_meta.type:
            self.input_dtype = np.float16
        else:
            self.input_dtype = np.float32

        self.input_size = DETECTOR_INPUT_SIZE
        shape = self.input_meta.shape
        if len(shape) == 4:
            if self.is_nhwc_uint8 and isinstance(shape[1], int) and isinstance(shape[2], int):
                self.input_size = (int(shape[2]), int(shape[1]))
            elif not self.is_nhwc_uint8 and isinstance(shape[2], int) and isinstance(shape[3], int):
                self.input_size = (int(shape[3]), int(shape[2]))
        self.class_names = class_names or CLASS_NAMES
        self.nms_iou_threshold = nms_iou_threshold
        self._runner = IOBindingSession(self.session, self.provider)

    def _preprocess(self, image: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        padded, scale, (pad_x, pad_y) = _letterbox(image, self.input_size)
        if self.is_nhwc_uint8:
            return np.ascontiguousarray(padded[np.newaxis, ...]), scale, (pad_x, pad_y)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1))
        tensor = (chw.astype(np.float32) / 255.0)[np.newaxis, ...]
        if self.input_dtype == np.float16:
            tensor = tensor.astype(np.float16)
        return np.ascontiguousarray(tensor), scale, (pad_x, pad_y)

    def _postprocess_single(
        self,
        raw_out: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_x: float,
        pad_y: float,
        conf_threshold: float,
    ) -> list[Detection]:
        detections: list[Detection] = []
        arr = raw_out.astype(np.float32)

        # Case 1: End-to-end YOLO26n output (N, 6) -> [x1, y1, x2, y2, conf, cls_id]
        if arr.ndim == 2 and arr.shape[1] == 6:
            mask = arr[:, 4] >= conf_threshold
            for row in arr[mask]:
                x1 = int(round(max(0.0, min(float(orig_w), (row[0] - pad_x) / scale))))
                y1 = int(round(max(0.0, min(float(orig_h), (row[1] - pad_y) / scale))))
                x2 = int(round(max(0.0, min(float(orig_w), (row[2] - pad_x) / scale))))
                y2 = int(round(max(0.0, min(float(orig_h), (row[3] - pad_y) / scale))))
                if x2 <= x1 or y2 <= y1:
                    continue
                conf = float(row[4])
                cls_id = int(round(float(row[5])))
                detections.append(
                    Detection(
                        class_id=cls_id,
                        label=self.class_names.get(cls_id, f"unknown_{cls_id}"),
                        confidence=conf,
                        bbox_xyxy=(x1, y1, x2, y2),
                        bbox_norm=(
                            x1 / max(1, orig_w),
                            y1 / max(1, orig_h),
                            x2 / max(1, orig_w),
                            y2 / max(1, orig_h),
                        ),
                    )
                )
            return detections

        # Case 2: Raw anchor predictions (4+C, N) or (N, 4+C)
        if arr.ndim == 2:
            if arr.shape[0] < arr.shape[1]:
                arr = arr.T
            boxes_cxcywh = arr[:, :4]
            scores = arr[:, 4:]
            cls_ids = np.argmax(scores, axis=1)
            confs = scores[np.arange(len(scores)), cls_ids]
            keep_mask = confs >= conf_threshold
            if not np.any(keep_mask):
                return []

            boxes_cxcywh = boxes_cxcywh[keep_mask]
            cls_ids = cls_ids[keep_mask]
            confs = confs[keep_mask]

            x1s = (boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0 - pad_x) / scale
            y1s = (boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0 - pad_y) / scale
            ws = boxes_cxcywh[:, 2] / scale
            hs = boxes_cxcywh[:, 3] / scale

            # Offset per class so NMS operates class-independently
            offset = cls_ids.astype(np.float32) * float(max(orig_w, orig_h) + 100)
            nms_boxes = np.stack([x1s + offset, y1s + offset, ws, hs], axis=1).tolist()
            indices = cv2.dnn.NMSBoxes(
                nms_boxes, confs.tolist(), conf_threshold, self.nms_iou_threshold
            )
            if len(indices) == 0:
                return []
            for idx in np.asarray(indices).reshape(-1):
                x1 = int(round(max(0.0, min(float(orig_w), x1s[idx]))))
                y1 = int(round(max(0.0, min(float(orig_h), y1s[idx]))))
                x2 = int(round(max(0.0, min(float(orig_w), x1s[idx] + ws[idx]))))
                y2 = int(round(max(0.0, min(float(orig_h), y1s[idx] + hs[idx]))))
                if x2 <= x1 or y2 <= y1:
                    continue
                cls_id = int(cls_ids[idx])
                detections.append(
                    Detection(
                        class_id=cls_id,
                        label=self.class_names.get(cls_id, f"unknown_{cls_id}"),
                        confidence=float(confs[idx]),
                        bbox_xyxy=(x1, y1, x2, y2),
                        bbox_norm=(
                            x1 / max(1, orig_w),
                            y1 / max(1, orig_h),
                            x2 / max(1, orig_w),
                            y2 / max(1, orig_h),
                        ),
                    )
                )
        return detections

    def detect(
        self,
        image: np.ndarray,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    ) -> list[Detection]:
        orig_h, orig_w = image.shape[:2]
        inp, scale, (pad_x, pad_y) = self._preprocess(image)
        output = self._runner.run(inp)
        return self._postprocess_single(
            output[0], orig_w, orig_h, scale, pad_x, pad_y, conf_threshold
        )

    def detect_batch(
        self,
        images: list[np.ndarray],
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    ) -> list[list[Detection]]:
        if not images:
            return []
        # ORT CUDA EP invalidates cuDNN plans when batch changes, so keep CUDA fixed at B=1.
        if len(images) == 1 or self.provider == "CUDAExecutionProvider":
            return [self.detect(img, conf_threshold=conf_threshold) for img in images]

        prepped = [self._preprocess(img) for img in images]
        max_batch = 16
        results: list[list[Detection]] = []
        for start in range(0, len(images), max_batch):
            sub_images = images[start : start + max_batch]
            sub_prepped = prepped[start : start + max_batch]
            batch_tensor = np.concatenate([p[0] for p in sub_prepped], axis=0)
            orig_b = len(sub_images)
            try:
                outputs = self._runner.run(batch_tensor)[:orig_b]
                for idx, (img, (_, scale, (pad_x, pad_y))) in enumerate(zip(sub_images, sub_prepped)):
                    oh, ow = img.shape[:2]
                    results.append(
                        self._postprocess_single(
                            outputs[idx], ow, oh, scale, pad_x, pad_y, conf_threshold
                        )
                    )
            except Exception:
                # Static-batch ONNX fallback when model batch dim is fixed at 1
                for img in sub_images:
                    results.append(self.detect(img, conf_threshold=conf_threshold))
        return results
