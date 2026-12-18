from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..config import OCR_INPUT_HEIGHT, OCR_MAX_WIDTH, OCR_MIN_WIDTH
from ..runtime.backend import IOBindingSession, RuntimeBackend


@dataclass
class OCRTextResult:
    text: str
    confidence: float
    char_confidences: list[float]


def _load_vocab(vocab_path: Path, vocab_dim: Optional[int] = None) -> list[str]:
    raw_lines = vocab_path.read_text(encoding="utf-8").splitlines()
    vocab = ["<blank>"] + raw_lines
    if not raw_lines or raw_lines[-1] != " ":
        vocab.append(" ")
    if vocab_dim is not None:
        while len(vocab) < vocab_dim:
            vocab.append(" ")
    return vocab


def _split_multiline_crop(crop_bgr: np.ndarray) -> list[np.ndarray]:
    """Split wrapped multi-line item_name crops into single-line strips using horizontal gradients."""
    h, w = crop_bgr.shape[:2]
    if h < 24 or w < 8:
        return [crop_bgr]

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dx = np.abs(np.diff(gray, axis=1))
    row_edge = np.percentile(dx, 95, axis=1)
    baseline = float(np.percentile(row_edge, 20))
    peak = float(np.max(row_edge))
    if peak - baseline < 6.0:
        return [crop_bgr]

    thresh = baseline + 0.30 * (peak - baseline)
    active = row_edge > thresh

    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for y in range(h):
        if active[y] and not in_run:
            in_run = True
            start = y
        elif not active[y] and in_run:
            in_run = False
            if (y - start) >= 5:
                runs.append((start, y))
    if in_run and (h - start) >= 5:
        runs.append((start, h))

    merged: list[tuple[int, int]] = []
    for s, e in runs:
        if merged and (s - merged[-1][1]) <= 1:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    if len(merged) <= 1:
        return [crop_bgr]
    return [crop_bgr[max(0, s - 2) : min(h, e + 2), :] for s, e in merged]


def _maybe_stretch_contrast(crop_bgr: np.ndarray) -> np.ndarray:
    """Enhance low-contrast recolored UI crops without distorting normal crops."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(gray, (2, 98))
    if (hi - lo) >= 55.0 or (hi - lo) < 3.0:
        return crop_bgr
    stretched = (crop_bgr.astype(np.float32) - float(lo)) * (220.0 / max(1.0, float(hi - lo))) + 18.0
    return np.clip(stretched, 0, 255).astype(np.uint8)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)


class ONNXTextRecognizer:
    """Recognition-only STR engine using PP-OCRv4-rec ONNX with aspect-ratio bucketing."""

    def __init__(
        self,
        model_path: Path,
        vocab_path: Path,
        backend: RuntimeBackend,
        width_bucket_step: int = 32,
        input_name: str = "x",
        input_layout: Optional[str] = None,
    ):
        self.session, self.provider = backend.create_session(
            model_path,
            trt_shape_profile=(
                (1, 3, OCR_INPUT_HEIGHT, OCR_MIN_WIDTH),
                (4, 3, OCR_INPUT_HEIGHT, 160),
                (32, 3, OCR_INPUT_HEIGHT, OCR_MAX_WIDTH),
            ),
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
        self.width_bucket_step = width_bucket_step
        self._runner = IOBindingSession(self.session, self.provider)

        output_shape = self.session.get_outputs()[0].shape
        raw_vocab = _load_vocab(vocab_path)
        vocab_dim = (
            int(output_shape[-1])
            if output_shape and isinstance(output_shape[-1], int)
            else len(raw_vocab)
        )
        self.vocab = _load_vocab(vocab_path, vocab_dim=vocab_dim)
        self.robux_allowed_mask = np.zeros(vocab_dim, dtype=bool)
        self.robux_allowed_mask[0] = True  # CTC blank
        for idx, ch in enumerate(self.vocab):
            if idx < vocab_dim and ch in "0123456789,":
                self.robux_allowed_mask[idx] = True

    def _prepare_strip(self, strip_bgr: np.ndarray) -> np.ndarray:
        h, w = strip_bgr.shape[:2]
        safe_h = max(1, h)
        safe_w = max(1, w)
        enhanced = _maybe_stretch_contrast(strip_bgr)
        target_w = int(round(safe_w * (OCR_INPUT_HEIGHT / float(safe_h))))
        target_w = max(OCR_MIN_WIDTH, min(OCR_MAX_WIDTH, target_w))
        interp = cv2.INTER_CUBIC if safe_h < OCR_INPUT_HEIGHT else cv2.INTER_AREA
        return cv2.resize(enhanced, (target_w, OCR_INPUT_HEIGHT), interpolation=interp)

    def _run_bucketed_inference(self, strips: list[np.ndarray]) -> list[np.ndarray]:
        """Sort strips by width, pad each tight bucket with edge replication, and run ONNX."""
        if not strips:
            return []

        is_cuda = getattr(self, "provider", None) == "CUDAExecutionProvider"
        is_nhwc_u8 = bool(getattr(self, "is_nhwc_uint8", False))
        runner = getattr(self, "_runner", None)

        prepped = [self._prepare_strip(s) for s in strips]
        raw_outputs: list[Optional[np.ndarray]] = [None] * len(strips)
        if is_cuda:
            # Pin CUDA OCR to one fixed (B=8, W=OCR_MAX_WIDTH) shape to prevent cuDNN plan re-search.
            max_batch = 8
            buckets: list[list[tuple[int, np.ndarray]]] = [list(enumerate(prepped))]
        else:
            max_batch = 32
            indexed = sorted(enumerate(prepped), key=lambda pair: pair[1].shape[1])
            buckets = []
            for orig_idx, img in indexed:
                w = img.shape[1]
                if not buckets or (w - buckets[-1][0][1].shape[1]) > self.width_bucket_step:
                    buckets.append([(orig_idx, img)])
                else:
                    buckets[-1].append((orig_idx, img))

        for bucket in buckets:
            for start in range(0, len(bucket), max_batch):
                sub_bucket = bucket[start : start + max_batch]
                if is_cuda:
                    bucket_w = OCR_MAX_WIDTH
                else:
                    max_w = max(item[1].shape[1] for item in sub_bucket)
                    # Align to multiple of 8 for clean CNN downsampling
                    bucket_w = int(math.ceil(max_w / 8.0) * 8)

                batch_imgs = []
                for _, img in sub_bucket:
                    pad_r = bucket_w - img.shape[1]
                    if pad_r > 0:
                        edge_strip = img[:, -min(2, img.shape[1]) :, :]
                        pad_color = tuple(int(v) for v in np.median(edge_strip.reshape(-1, 3), axis=0))
                        img = cv2.copyMakeBorder(
                            img, 0, 0, 0, pad_r, cv2.BORDER_CONSTANT, value=pad_color
                        )
                    if is_nhwc_u8:
                        batch_imgs.append(img)
                    else:
                        normed = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
                        batch_imgs.append(np.transpose(normed, (2, 0, 1)))

                batch_tensor = np.ascontiguousarray(np.stack(batch_imgs, axis=0))
                if not is_nhwc_u8 and self.input_dtype == np.float16:
                    batch_tensor = batch_tensor.astype(np.float16)

                orig_b = len(sub_bucket)
                run_tensor = batch_tensor
                if is_cuda and orig_b < max_batch:
                    pad_tail = np.repeat(batch_tensor[-1:], max_batch - orig_b, axis=0)
                    run_tensor = np.concatenate([batch_tensor, pad_tail], axis=0)

                if runner is not None:
                    preds = runner.run(run_tensor)[:orig_b].astype(np.float32)
                else:
                    preds = self.session.run(None, {self.input_name: run_tensor})[0][:orig_b].astype(np.float32)
                for row_i, (orig_idx, img) in enumerate(sub_bucket):
                    # Trim timesteps proportional to actual unpadded width so padding doesn't emit junk
                    valid_steps = max(1, int(math.ceil(preds.shape[1] * (img.shape[1] / float(bucket_w)))))
                    raw_outputs[orig_idx] = preds[row_i, :valid_steps, :]

        return [arr for arr in raw_outputs if arr is not None]

    def _decode_ctc(
        self,
        timestep_scores: np.ndarray,
        *,
        masked_robux: bool = False,
    ) -> OCRTextResult:
        # Handle either probability outputs (rows sum ~1) or raw logits
        row_sum = float(np.sum(timestep_scores[0])) if len(timestep_scores) > 0 else 1.0
        if abs(row_sum - 1.0) > 0.05 or np.min(timestep_scores) < 0.0:
            raw_probs = _softmax(timestep_scores)
        else:
            raw_probs = timestep_scores

        if masked_robux:
            vocab_dim = raw_probs.shape[-1]
            mask = self.robux_allowed_mask[:vocab_dim]
            selection_scores = np.where(mask[None, :], raw_probs, -1.0)
            pred_ids = np.argmax(selection_scores, axis=-1)
        else:
            pred_ids = np.argmax(raw_probs, axis=-1)

        prev = 0
        chars: list[str] = []
        char_confs: list[float] = []
        for t, tid_raw in enumerate(pred_ids):
            tid = int(tid_raw)
            if tid != 0 and tid != prev and tid < len(self.vocab):
                chars.append(self.vocab[tid])
                char_confs.append(float(raw_probs[t, tid]))
            prev = tid

        text = "".join(chars).strip()
        if char_confs:
            # Geometric mean of decoded character probabilities
            log_sum = sum(math.log(max(c, 1e-8)) for c in char_confs)
            geom_conf = float(math.exp(log_sum / len(char_confs)))
        else:
            geom_conf = 0.0

        return OCRTextResult(text=text, confidence=geom_conf, char_confidences=char_confs)

    def recognize_batch(
        self,
        item_name_crops: list[np.ndarray],
        robux_value_crops: list[np.ndarray],
    ) -> tuple[list[OCRTextResult], list[OCRTextResult]]:
        """Recognize item names (splitting multi-line boxes) and Robux digits in one bucketed pass."""
        all_strips: list[np.ndarray] = []
        item_strip_spans: list[tuple[int, int]] = []
        robux_indices: list[int] = []

        for crop in item_name_crops:
            if crop.size == 0 or crop.shape[0] <= 0 or crop.shape[1] <= 0:
                item_strip_spans.append((0, 0))
                continue
            strips = _split_multiline_crop(crop)
            start = len(all_strips)
            all_strips.extend(strips)
            item_strip_spans.append((start, len(all_strips)))

        for crop in robux_value_crops:
            if crop.size == 0 or crop.shape[0] <= 0 or crop.shape[1] <= 0:
                robux_indices.append(-1)
                continue
            robux_indices.append(len(all_strips))
            all_strips.append(crop)

        if not all_strips:
            empty_items = [OCRTextResult("", 0.0, []) for _ in item_name_crops]
            empty_robux = [OCRTextResult("", 0.0, []) for _ in robux_value_crops]
            return empty_items, empty_robux

        raw_preds = self._run_bucketed_inference(all_strips)

        item_results: list[OCRTextResult] = []
        for start, end in item_strip_spans:
            if end <= start:
                item_results.append(OCRTextResult("", 0.0, []))
                continue
            line_res = [self._decode_ctc(raw_preds[idx], masked_robux=False) for idx in range(start, end)]
            texts = [r.text for r in line_res if r.text]
            joined = " ".join(texts).strip()
            all_confs = [c for r in line_res for c in r.char_confidences]
            if all_confs:
                geom = float(math.exp(sum(math.log(max(c, 1e-8)) for c in all_confs) / len(all_confs)))
            else:
                geom = 0.0
            item_results.append(OCRTextResult(text=joined, confidence=geom, char_confidences=all_confs))

        robux_results: list[OCRTextResult] = []
        for idx in robux_indices:
            if idx < 0:
                robux_results.append(OCRTextResult("", 0.0, []))
                continue
            robux_results.append(self._decode_ctc(raw_preds[idx], masked_robux=True))

        return item_results, robux_results

    @staticmethod
    def parse_robux_int(raw_text: str) -> int:
        digits = "".join(ch for ch in raw_text if ch.isdigit())
        return int(digits) if digits else 0
