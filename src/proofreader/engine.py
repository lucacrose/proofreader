from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import time
from typing import Iterable, Iterator, Optional, Union
import warnings

import cv2
import numpy as np

from .assets import AssetManager
from .config import (
    CANDIDATE_POOL_K,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_TOP_K,
    GRID_PRIOR_CONF_THRESHOLD,
    INTRA_PANEL_CONF_THRESHOLD,
)
from .pipeline.detector import ONNXDetector, _letterbox
from .pipeline.embedder import VisualEmbedder
from .pipeline.fusion import FusionConfig, MultimodalFusion, VisualMatchResult
from .pipeline.ocr import ONNXTextRecognizer, OCRTextResult
from .pipeline.resolver import ResolvedCard, ResolvedRobuxBox, ResolvedTradeLayout, SpatialResolver
from .runtime.backend import RuntimeBackend
from .schema import (
    Detection,
    ItemPrediction,
    LatencyBreakdown,
    RobuxPrediction,
    TradePrediction,
    TradeSidePrediction,
)

ImageInput = Union[str, Path, np.ndarray, bytes, io.BytesIO]
_TURBO_JPEG = None
_TURBO_CHECKED = False


def _get_turbojpeg():
    global _TURBO_JPEG, _TURBO_CHECKED
    if not _TURBO_CHECKED:
        _TURBO_CHECKED = True
        try:
            from turbojpeg import TurboJPEG

            _TURBO_JPEG = TurboJPEG()
        except Exception:
            _TURBO_JPEG = None
    return _TURBO_JPEG


def load_image(image: ImageInput) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image

    if isinstance(image, io.BytesIO):
        image = image.getvalue()

    if isinstance(image, bytes):
        if image[:3] == b"\xff\xd8\xff":
            tj = _get_turbojpeg()
            if tj is not None:
                try:
                    return tj.decode(image)
                except Exception:
                    pass
        nparr = np.frombuffer(image, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image from bytes")
        return img

    image_str = str(image)
    if image_str.lower().endswith((".jpg", ".jpeg")):
        tj = _get_turbojpeg()
        if tj is not None:
            try:
                with open(image_str, "rb") as f:
                    return tj.decode(f.read())
            except Exception:
                pass
    img = cv2.imread(image_str)
    if img is None:
        raise ValueError(f"Failed to load image: {image_str}")
    return img


class TradeEngine:
    """Unified ONNX Runtime trade proof analysis engine."""

    def __init__(
        self,
        device: str = "auto",
        precision: str = "auto",
        top_k: int = DEFAULT_TOP_K,
        bundle_dir: Optional[Path] = None,
        warmup: bool = False,
    ):
        self.default_top_k = top_k
        self.backend = RuntimeBackend(
            device=device,
            precision=precision,
            cudnn_search="EXHAUSTIVE" if warmup else "HEURISTIC",
        )
        bundle_mgr = AssetManager(bundle_dir=bundle_dir)
        bundle_prec = self.backend.selection.bundle_precision
        if (
            self.backend.selection.provider == "TensorrtExecutionProvider"
            and bundle_prec == "int8"
        ):
            bundle_prec = "trt_int8"
        self.assets = bundle_mgr.ensure_bundle(precision=bundle_prec)

        self.detector = ONNXDetector(
            self.assets.detector_path,
            self.backend,
            **self._stage_kwargs(self.assets.detector_input_name, self.assets.detector_input_layout),
        )

        # Prevent FP16 models from running on CPU fallback when GPU EP init fails (full or partial)
        cpu_assets = None
        cpu_backend = None
        if (
            self.backend.precision == "auto"
            and self.assets.precision == "fp16"
            and self.detector.provider == "CPUExecutionProvider"
        ):
            int8_assets = bundle_mgr.ensure_bundle(precision="int8")
            if int8_assets.precision == "int8":
                warnings.warn(
                    f"Selected GPU provider ({self.backend.selection.provider}) fell back to CPUExecutionProvider; "
                    "switching from FP16 to INT8 CPU bundle.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.assets = int8_assets
                self.backend = RuntimeBackend(device="cpu", precision="int8")
                self.detector = ONNXDetector(
                    self.assets.detector_path,
                    self.backend,
                    **self._stage_kwargs(
                        self.assets.detector_input_name, self.assets.detector_input_layout
                    ),
                )

        self.item_db: list[dict] = json.loads(
            self.assets.item_database_path.read_text(encoding="utf-8")
        )
        self.resolver = SpatialResolver(recover_missing_rois=True)
        self.embedder = VisualEmbedder(
            self.assets.embedder_path,
            self.assets.prototypes_path,
            self.backend,
            **self._stage_kwargs(self.assets.embedder_input_name, self.assets.embedder_input_layout),
        )
        self.ocr = ONNXTextRecognizer(
            self.assets.ocr_rec_path,
            self.assets.ocr_vocab_path,
            self.backend,
            **self._stage_kwargs(self.assets.ocr_input_name, self.assets.ocr_input_layout),
        )

        if self.backend.precision == "auto" and self.assets.precision == "fp16":
            if (
                self.embedder.provider == "CPUExecutionProvider"
                or self.ocr.provider == "CPUExecutionProvider"
            ):
                cpu_assets = cpu_assets or bundle_mgr.ensure_bundle(precision="int8")
                if cpu_assets.precision == "int8":
                    cpu_backend = cpu_backend or RuntimeBackend(device="cpu", precision="int8")
                    if self.embedder.provider == "CPUExecutionProvider":
                        warnings.warn(
                            "Embedder fell back to CPUExecutionProvider; reloading INT8 embedder.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        self.embedder = VisualEmbedder(
                            cpu_assets.embedder_path,
                            cpu_assets.prototypes_path,
                            cpu_backend,
                            **self._stage_kwargs(
                                cpu_assets.embedder_input_name, cpu_assets.embedder_input_layout
                            ),
                        )
                    if self.ocr.provider == "CPUExecutionProvider":
                        warnings.warn(
                            "OCR fell back to CPUExecutionProvider; reloading CPU OCR model.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        self.ocr = ONNXTextRecognizer(
                            cpu_assets.ocr_rec_path,
                            cpu_assets.ocr_vocab_path,
                            cpu_backend,
                            **self._stage_kwargs(
                                cpu_assets.ocr_input_name, cpu_assets.ocr_input_layout
                            ),
                        )

        if hasattr(self.ocr, "set_item_names"):
            self.ocr.set_item_names([str(item["name"]) for item in self.item_db])

        fusion_cfg = FusionConfig.from_json(self.assets.fusion_config_path)
        self.fusion = MultimodalFusion(
            item_db=self.item_db,
            id_to_index=self.embedder.id_to_index,
            config=fusion_cfg,
        )
        self.providers = {
            "detector": self.detector.provider,
            "embedder": self.embedder.provider,
            "ocr": self.ocr.provider,
        }
        unique_provs = list(dict.fromkeys(self.providers.values()))
        if len(unique_provs) == 1:
            self.provider = unique_provs[0]
        else:
            warnings.warn(
                f"Mixed execution providers active across pipeline stages: {self.providers}",
                RuntimeWarning,
                stacklevel=2,
            )
            self.provider = f"mixed({','.join(unique_provs)})"
        self.model_version = self.assets.model_version
        self._executor: Optional[ThreadPoolExecutor] = None
        if warmup:
            self.warmup()

    def _get_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
            self._executor = executor
        return executor

    def close(self) -> None:
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=False)
            self._executor = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def warmup(self) -> None:
        """Warm expected static/bucket shapes on GPU EPs to avoid first-call autotune spikes."""
        det_w, det_h = self.detector.input_size
        dummy_img = np.zeros((det_h, det_w, 3), dtype=np.uint8)
        for _ in range(2):
            self.detector.detect(dummy_img)
        if self.detector.provider == "TensorrtExecutionProvider":
            self.detector.detect_batch([dummy_img] * 4)

        emb_w, emb_h = self.embedder.input_size
        dummy_crop = np.zeros((emb_h, emb_w, 3), dtype=np.uint8)
        if self.embedder.provider == "CUDAExecutionProvider":
            for _ in range(2):
                self.embedder.encode_crops([dummy_crop] * 8)
        else:
            emb_batches = (1, 4, 8) if self.embedder.provider == "TensorrtExecutionProvider" else (1, 4)
            for bs in emb_batches:
                self.embedder.encode_crops([dummy_crop] * bs)

        if self.ocr.provider == "CUDAExecutionProvider":
            dummy_strip = np.zeros((48, 320, 3), dtype=np.uint8)
            for _ in range(2):
                self.ocr.recognize_batch([dummy_strip] * 8, [])
        else:
            ocr_batches = (1, 4) if self.ocr.provider == "TensorrtExecutionProvider" else (1,)
            ocr_widths = (128, 256) if self.ocr.provider == "TensorrtExecutionProvider" else (128,)
            for bs in ocr_batches:
                for ow in ocr_widths:
                    dummy_strip = np.zeros((48, ow, 3), dtype=np.uint8)
                    self.ocr.recognize_batch([dummy_strip] * bs, [])

    @staticmethod
    def _stage_kwargs(input_name: Optional[str], input_layout: Optional[str]) -> dict[str, str]:
        kwargs: dict[str, str] = {}
        if input_name:
            kwargs["input_name"] = input_name
        if input_layout:
            kwargs["input_layout"] = input_layout
        return kwargs

    @staticmethod
    def _safe_crop(
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        pad: int = 0,
    ) -> Optional[np.ndarray]:
        h, w = image.shape[:2]
        x1 = max(0, int(bbox[0]) - pad)
        y1 = max(0, int(bbox[1]) - pad)
        x2 = min(w, int(bbox[2]) + pad)
        y2 = min(h, int(bbox[3]) + pad)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = image[y1:y2, x1:x2]
        return crop if crop.size > 0 else None

    @staticmethod
    def _is_blank_thumbnail_crop(crop: np.ndarray) -> bool:
        """Detect unloaded flat placeholder thumbnails (ignoring corner badges & #serial overlays)."""
        h, w = crop.shape[:2]
        if h < 12 or w < 12:
            return False
        inner = crop[
            int(0.18 * h) : max(int(0.18 * h) + 1, int(0.75 * h)),
            int(0.18 * w) : max(int(0.18 * w) + 1, int(0.82 * w)),
        ]
        if inner.size == 0:
            return False
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY) if inner.ndim == 3 else inner
        p05, p95 = np.percentile(gray, (5, 95))
        return float(p95 - p05) <= 2.0

    @staticmethod
    def _crop_robux_value(
        image: np.ndarray,
        rbox: ResolvedRobuxBox,
        pad_mode: str = "default",
        sharpen: bool = False,
    ) -> Optional[np.ndarray]:
        """Extract Robux value crop with mode-specific padding and optional 2-scale sharpen."""
        if rbox.value is None:
            return None
        h, w = image.shape[:2]
        vx1, vy1, vx2, vy2 = rbox.value.bbox_xyxy
        lx1, ly1, lx2, ly2 = rbox.line.bbox_xyxy
        bw = max(1, vx2 - vx1)
        bh = max(1, vy2 - vy1)
        if pad_mode == "wide":
            px_left = max(3, int(round(0.08 * bw)))
            px_right = max(5, int(round(0.14 * bw)))
            py = max(4, int(round(0.18 * bh)))
            x1 = max(0, max(min(vx1, lx1), vx1 - px_left))
            y1 = max(0, vy1 - py)
            x2 = min(w, vx2 + px_right)
            y2 = min(h, vy2 + py)
        elif pad_mode == "tight":
            px_right = max(3, int(round(0.08 * bw)))
            py = max(2, int(round(0.08 * bh)))
            x1 = max(0, vx1)
            y1 = max(0, max(min(vy1, ly1), vy1 - py))
            x2 = min(w, max(vx2, min(lx2, vx2 + px_right)))
            y2 = min(h, max(vy2, min(ly2, vy2 + py)))
        elif pad_mode == "trim_left":
            trim = min(max(1, bw // 10), max(1, int(round(0.16 * bh))))
            px_right = max(3, int(round(0.08 * bw)))
            py = max(2, int(round(0.08 * bh)))
            x1 = min(vx2 - 1, max(0, vx1 + trim))
            y1 = max(0, max(min(vy1, ly1), vy1 - py))
            x2 = min(w, max(vx2, min(lx2, vx2 + px_right)))
            y2 = min(h, max(vy2, min(ly2, vy2 + py)))
        else:
            px_left = max(3, int(round(0.06 * bw)))
            px_right = max(3, int(round(0.08 * bw)))
            py = max(2, int(round(0.08 * bh)))
            x1 = max(0, max(min(vx1, lx1), vx1 - px_left))
            y1 = max(0, max(min(vy1, ly1), vy1 - py))
            x2 = min(w, max(vx2, min(lx2, vx2 + px_right)))
            y2 = min(h, max(vy2, min(ly2, vy2 + py)))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        if sharpen:
            if pad_mode == "wide" and crop.shape[0] < 32:
                crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            blurred = cv2.GaussianBlur(crop, (0, 0), 1.0)
            crop = cv2.addWeighted(crop, 1.45, blurred, -0.45, 0)
        return crop

    @staticmethod
    def _needs_robux_tta(res: OCRTextResult) -> bool:
        if not res.text.strip():
            return True
        if res.confidence < 0.90:
            return True
        return bool(res.char_confidences and min(res.char_confidences) < 0.80)

    @staticmethod
    def _select_best_robux_ocr(
        orig: OCRTextResult,
        tta_candidates: list[tuple[str, OCRTextResult]],
    ) -> OCRTextResult:
        """Select highest-confidence valid Robux OCR result across gated TTA views."""
        orig_digits = "".join(ch for ch in orig.text if ch.isdigit())
        best = orig
        best_has_digit = bool(orig_digits)
        for mode, cand in tta_candidates:
            cand_digits = "".join(ch for ch in cand.text if ch.isdigit())
            if not cand_digits:
                continue
            if not best_has_digit:
                best = cand
                best_has_digit = True
                continue
            if mode == "trim_left" and len(cand_digits) < len(orig_digits) and orig_digits.endswith(cand_digits):
                # Only drop a leading char via trim_left when it looks like a low-conf coin bleed.
                lead_conf = orig.char_confidences[0] if orig.char_confidences else 1.0
                if len(cand_digits) < 2 or not (orig_digits[0] in ("8", "9") or lead_conf < 0.72):
                    continue
                if cand.confidence >= best.confidence + 0.04:
                    best = cand
            elif cand.confidence > best.confidence:
                best = cand
        return best

    def _make_robux(
        self, side_name: str, rbox: Optional[ResolvedRobuxBox], ocr_robux_map: dict[str, OCRTextResult]
    ) -> Optional[RobuxPrediction]:
        if rbox is None or rbox.value is None:
            return None
        ocr_r = ocr_robux_map.get(side_name)
        raw_text = ocr_r.text if ocr_r else ""
        top_k_vals: list[tuple[int, float]] = []
        if ocr_r and ocr_r.hypotheses:
            seen_vals: set[int] = set()
            for cand_txt, cand_prob in ocr_r.hypotheses:
                val = self.ocr.parse_robux_int(cand_txt)
                if val not in seen_vals:
                    seen_vals.add(val)
                    top_k_vals.append((val, float(cand_prob)))
        return RobuxPrediction(
            value=self.ocr.parse_robux_int(raw_text),
            confidence=ocr_r.confidence if ocr_r else 0.0,
            raw_text=raw_text,
            char_confidences=list(ocr_r.char_confidences) if ocr_r else [],
            line_bbox=rbox.line.bbox_xyxy,
            value_bbox=rbox.value.bbox_xyxy,
            det_confidence=rbox.line.confidence,
            top_k=top_k_vals,
        )

    def _run_stages_after_detection(
        self,
        images_np: list[np.ndarray],
        batch_detections: list[list[Detection]],
        preprocess_ms: float,
        detect_ms: float,
        top_k: int,
        t_start: float,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    ) -> list[TradePrediction]:
        n = len(images_np)

        # Stage 1b: Spatial layout resolution per image
        t0 = time.perf_counter()
        layouts: list[ResolvedTradeLayout] = []
        cards_by_img: list[list[tuple[str, int, ResolvedCard]]] = []
        filtered_detections: list[list[Detection]] = []
        for img_np, dets in zip(images_np, batch_detections):
            img_h, img_w = img_np.shape[:2]
            admitted_dets = self.resolver._admit_intra_panel(
                dets, anchor_conf=conf_threshold, intra_conf=INTRA_PANEL_CONF_THRESHOLD
            )
            filtered_detections.append(admitted_dets)
            layout = self.resolver.resolve(admitted_dets, image_size=(img_w, img_h))
            layouts.append(layout)
            cards: list[tuple[str, int, ResolvedCard]] = []
            for side_name, card_list in (
                ("outgoing", layout.outgoing_cards),
                ("incoming", layout.incoming_cards),
            ):
                for idx, rc in enumerate(card_list):
                    cards.append((side_name, idx, rc))
            cards_by_img.append(cards)
        resolve_ms = ((time.perf_counter() - t0) * 1000.0) / n

        # Stage 2: Single cross-image batched visual embedding pass
        t0 = time.perf_counter()
        all_thumb_crops: list[np.ndarray] = []
        all_thumb_keys: list[tuple[int, str, int]] = []
        blank_thumb_keys: list[set[tuple[str, int]]] = [set() for _ in range(n)]
        for img_idx, (img_np, cards) in enumerate(zip(images_np, cards_by_img)):
            for side_name, idx, rc in cards:
                if rc.thumb is not None:
                    crop = self._safe_crop(img_np, rc.thumb.bbox_xyxy, pad=0)
                    if crop is None:
                        continue
                    # Skip unloaded flat placeholder thumbnails and synthetic blank ROIs
                    if self._is_blank_thumbnail_crop(crop) or (
                        rc.thumb.confidence <= 0.0 and float(np.std(crop)) < 14.0
                    ):
                        blank_thumb_keys[img_idx].add((side_name, idx))
                        continue
                    all_thumb_crops.append(crop)
                    all_thumb_keys.append((img_idx, side_name, idx))

        visual_by_img: list[dict[tuple[str, int], VisualMatchResult]] = [{} for _ in range(n)]
        if all_thumb_crops:
            matched = self.embedder.match_crops(
                all_thumb_crops, top_k=max(CANDIDATE_POOL_K, top_k), return_full=True
            )
            for (img_idx, side_name, card_idx), res in zip(all_thumb_keys, matched):
                visual_by_img[img_idx][(side_name, card_idx)] = res
        embed_ms = ((time.perf_counter() - t0) * 1000.0) / n

        # Stage 3: Fast-path gating + single cross-image batched STR OCR pass
        t0 = time.perf_counter()
        all_name_crops: list[np.ndarray] = []
        all_name_keys: list[tuple[int, str, int]] = []
        ocr_triggered_by_img: list[set[tuple[str, int]]] = [set() for _ in range(n)]

        for img_idx, (img_np, cards) in enumerate(zip(images_np, cards_by_img)):
            vis_map = visual_by_img[img_idx]
            for side_name, idx, rc in cards:
                key = (side_name, idx)
                vis = vis_map.get(key)
                if rc.thumb is not None and rc.thumb.confidence > 0.0 and self.fusion.passes_fastpath(vis):
                    continue
                ocr_triggered_by_img[img_idx].add(key)
                if rc.name is not None:
                    crop = self._safe_crop(img_np, rc.name.bbox_xyxy, pad=2)
                    if crop is not None:
                        all_name_crops.append(crop)
                        all_name_keys.append((img_idx, side_name, idx))

        all_robux_crops: list[np.ndarray] = []
        all_robux_keys: list[tuple[int, str]] = []
        all_robux_rboxes: list[ResolvedRobuxBox] = []
        for img_idx, (img_np, layout) in enumerate(zip(images_np, layouts)):
            for side_name, rbox in (
                ("outgoing", layout.outgoing_robux),
                ("incoming", layout.incoming_robux),
            ):
                if rbox is not None and rbox.value is not None:
                    crop = self._crop_robux_value(img_np, rbox)
                    if crop is not None:
                        all_robux_crops.append(crop)
                        all_robux_keys.append((img_idx, side_name))
                        all_robux_rboxes.append(rbox)

        ocr_items_by_img: list[dict[tuple[str, int], OCRTextResult]] = [{} for _ in range(n)]
        ocr_robux_by_img: list[dict[str, OCRTextResult]] = [{} for _ in range(n)]
        if all_name_crops or all_robux_crops:
            item_res, robux_res = self.ocr.recognize_batch(all_name_crops, all_robux_crops)
            for (img_idx, side_name, card_idx), res in zip(all_name_keys, item_res):
                ocr_items_by_img[img_idx][(side_name, card_idx)] = res

            tta_crops: list[np.ndarray] = []
            tta_meta: list[tuple[tuple[int, str], str]] = []
            for (img_idx, side_name), rbox, res in zip(all_robux_keys, all_robux_rboxes, robux_res):
                ocr_robux_by_img[img_idx][side_name] = res
                if not self._needs_robux_tta(res):
                    continue
                img_np = images_np[img_idx]
                wide_crop = self._crop_robux_value(img_np, rbox, pad_mode="wide", sharpen=True)
                if wide_crop is not None:
                    tta_crops.append(wide_crop)
                    tta_meta.append(((img_idx, side_name), "wide"))
                tight_crop = self._crop_robux_value(img_np, rbox, pad_mode="tight", sharpen=True)
                if tight_crop is not None:
                    tta_crops.append(tight_crop)
                    tta_meta.append(((img_idx, side_name), "tight"))
                digits_only = "".join(ch for ch in res.text if ch.isdigit())
                if len(digits_only) >= 3 and len(res.char_confidences) >= 2 and res.char_confidences[0] < 0.80:
                    trim_crop = self._crop_robux_value(img_np, rbox, pad_mode="trim_left", sharpen=True)
                    if trim_crop is not None:
                        tta_crops.append(trim_crop)
                        tta_meta.append(((img_idx, side_name), "trim_left"))

            if tta_crops:
                _, tta_res = self.ocr.recognize_batch([], tta_crops)
                grouped_tta: dict[tuple[int, str], list[tuple[str, OCRTextResult]]] = {}
                for (key, mode), cand in zip(tta_meta, tta_res):
                    grouped_tta.setdefault(key, []).append((mode, cand))
                for key, cands in grouped_tta.items():
                    img_idx, side_name = key
                    orig_res = ocr_robux_by_img[img_idx][side_name]
                    ocr_robux_by_img[img_idx][side_name] = self._select_best_robux_ocr(orig_res, cands)
        ocr_ms = ((time.perf_counter() - t0) * 1000.0) / n

        # Stage 4: Multimodal fusion & schema assembly
        t0 = time.perf_counter()
        assembled_sides: list[tuple[TradeSidePrediction, TradeSidePrediction]] = []
        for img_idx in range(n):
            layout = layouts[img_idx]
            cards = cards_by_img[img_idx]
            vis_map = visual_by_img[img_idx]
            ocr_item_map = ocr_items_by_img[img_idx]
            ocr_robux_map = ocr_robux_by_img[img_idx]
            triggered_keys = ocr_triggered_by_img[img_idx]

            side_items: dict[str, list[ItemPrediction]] = {"outgoing": [], "incoming": []}
            blank_keys = blank_thumb_keys[img_idx]
            for side_name, idx, rc in cards:
                key = (side_name, idx)
                ocr_res = ocr_item_map.get(key)
                is_blank_thumb = key in blank_keys
                pred_item = self.fusion.fuse_item(
                    det_confidence=rc.card.confidence,
                    card_bbox=rc.card.bbox_xyxy,
                    thumb_bbox=None if is_blank_thumb else (rc.thumb.bbox_xyxy if rc.thumb else None),
                    name_bbox=rc.name.bbox_xyxy if rc.name else None,
                    visual=vis_map.get(key),
                    ocr_raw_text=ocr_res.text if ocr_res else None,
                    ocr_confidence=ocr_res.confidence if ocr_res else None,
                    ocr_triggered=(key in triggered_keys),
                    top_k=top_k,
                    ocr_hypotheses=ocr_res.hypotheses if ocr_res else None,
                    thumb_confidence=0.0 if is_blank_thumb else (rc.thumb.confidence if rc.thumb else 0.0),
                )
                if (
                    pred_item.decision_source == "unresolved"
                    and not (
                        not is_blank_thumb
                        and rc.thumb is not None
                        and rc.thumb.confidence > 0.0
                        and key in vis_map
                    )
                ):
                    continue
                side_items[side_name].append(pred_item)

            outgoing_side = TradeSidePrediction(
                items=side_items["outgoing"],
                robux=self._make_robux("outgoing", layout.outgoing_robux, ocr_robux_map),
            )
            incoming_side = TradeSidePrediction(
                items=side_items["incoming"],
                robux=self._make_robux("incoming", layout.incoming_robux, ocr_robux_map),
            )
            assembled_sides.append((outgoing_side, incoming_side))

        fusion_ms = ((time.perf_counter() - t0) * 1000.0) / n
        total_ms = ((time.perf_counter() - t_start) * 1000.0) / n

        results: list[TradePrediction] = []
        for img_idx in range(n):
            img_h, img_w = images_np[img_idx].shape[:2]
            outgoing_side, incoming_side = assembled_sides[img_idx]
            results.append(
                TradePrediction(
                    outgoing=outgoing_side,
                    incoming=incoming_side,
                    detections=filtered_detections[img_idx],
                    split_y=layouts[img_idx].split_y,
                    split_method=layouts[img_idx].split_method,
                    image_size=(img_w, img_h),
                    model_version=self.model_version,
                    provider=self.provider,
                    latency=LatencyBreakdown(
                        preprocess_ms=preprocess_ms,
                        detect_ms=detect_ms,
                        resolve_ms=resolve_ms,
                        embed_ms=embed_ms,
                        ocr_ms=ocr_ms,
                        fusion_ms=fusion_ms,
                        total_ms=total_ms,
                    ),
                )
            )
        return results

    def analyze(
        self,
        image: ImageInput,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        top_k: Optional[int] = None,
    ) -> TradePrediction:
        t_start = time.perf_counter()
        k = self.default_top_k if top_k is None else top_k

        t0 = time.perf_counter()
        image_np = load_image(image)
        preprocess_ms = (time.perf_counter() - t0) * 1000.0

        detect_conf = min(conf_threshold, INTRA_PANEL_CONF_THRESHOLD, GRID_PRIOR_CONF_THRESHOLD)
        t0 = time.perf_counter()
        detections = self.detector.detect(image_np, conf_threshold=detect_conf)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        return self._run_stages_after_detection(
            images_np=[image_np],
            batch_detections=[detections],
            preprocess_ms=preprocess_ms,
            detect_ms=detect_ms,
            top_k=k,
            t_start=t_start,
            conf_threshold=conf_threshold,
        )[0]

    def analyze_batch(
        self,
        images: list[ImageInput],
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        top_k: Optional[int] = None,
    ) -> list[TradePrediction]:
        if not images:
            return []
        k = self.default_top_k if top_k is None else top_k
        n = len(images)
        detect_conf = min(conf_threshold, INTRA_PANEL_CONF_THRESHOLD, GRID_PRIOR_CONF_THRESHOLD)

        t_start = time.perf_counter()
        use_fused_parallel = (
            n >= 4
            and isinstance(getattr(self.detector, "is_nhwc_uint8", None), bool)
            and self.detector.is_nhwc_uint8
        )
        if use_fused_parallel:
            dw, dh = self.detector.input_size
            batch_canvas = np.empty((n, dh, dw, 3), dtype=np.uint8)
            executor = self._get_executor()

            def _decode_and_lb(idx: int, src: ImageInput):
                img = load_image(src)
                _, scale, pad_xy = _letterbox(img, (dw, dh), out=batch_canvas[idx])
                return img, (scale, pad_xy)

            t0 = time.perf_counter()
            items_out = list(executor.map(_decode_and_lb, range(n), images))
            preprocess_ms = ((time.perf_counter() - t0) * 1000.0) / n
            loaded = [row[0] for row in items_out]
            metas = [row[1] for row in items_out]

            t0 = time.perf_counter()
            batch_dets = self.detector.detect_preletterboxed_batch(
                loaded, batch_canvas, metas, conf_threshold=detect_conf
            )
            detect_ms = ((time.perf_counter() - t0) * 1000.0) / n
        else:
            t0 = time.perf_counter()
            if n >= 4:
                loaded = list(self._get_executor().map(load_image, images))
            else:
                loaded = [load_image(img) for img in images]
            preprocess_ms = ((time.perf_counter() - t0) * 1000.0) / n

            t0 = time.perf_counter()
            batch_dets = self.detector.detect_batch(loaded, conf_threshold=detect_conf)
            detect_ms = ((time.perf_counter() - t0) * 1000.0) / n

        return self._run_stages_after_detection(
            images_np=loaded,
            batch_detections=batch_dets,
            preprocess_ms=preprocess_ms,
            detect_ms=detect_ms,
            top_k=k,
            t_start=t_start,
            conf_threshold=conf_threshold,
        )

    def analyze_stream(
        self,
        images: Iterable[ImageInput],
        batch_size: int = 16,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        top_k: Optional[int] = None,
    ) -> Iterator[TradePrediction]:
        """Yield predictions with 2-slot double-buffered async decode/letterbox prefetch."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        k = self.default_top_k if top_k is None else top_k
        detect_conf = min(conf_threshold, INTRA_PANEL_CONF_THRESHOLD, GRID_PRIOR_CONF_THRESHOLD)
        use_prefetch = (
            batch_size >= 4
            and isinstance(getattr(self.detector, "is_nhwc_uint8", None), bool)
            and self.detector.is_nhwc_uint8
        )

        def _take_chunks(src_iter: Iterable[ImageInput]):
            chunk: list[ImageInput] = []
            for item in src_iter:
                chunk.append(item)
                if len(chunk) >= batch_size:
                    yield chunk
                    chunk = []
            if chunk:
                yield chunk

        chunk_iter = _take_chunks(images)
        if not use_prefetch:
            for chunk in chunk_iter:
                yield from self.analyze_batch(chunk, conf_threshold=conf_threshold, top_k=k)
            return

        dw, dh = self.detector.input_size
        executor = self._get_executor()

        def _prepare_batch(chunk: list[ImageInput]):
            t0 = time.perf_counter()
            m = len(chunk)
            canvas = np.empty((m, dh, dw, 3), dtype=np.uint8)

            def _work(idx: int, src: ImageInput):
                img = load_image(src)
                _, scale, pad_xy = _letterbox(img, (dw, dh), out=canvas[idx])
                return img, (scale, pad_xy)

            rows = list(executor.map(_work, range(m), chunk))
            loaded = [r[0] for r in rows]
            metas = [r[1] for r in rows]
            prep_ms = ((time.perf_counter() - t0) * 1000.0) / m
            return loaded, canvas, metas, prep_ms

        first_chunk = next(chunk_iter, None)
        if first_chunk is None:
            return
        prefetch_exec = ThreadPoolExecutor(max_workers=1)
        try:
            cur_future = prefetch_exec.submit(_prepare_batch, first_chunk)
            while True:
                next_chunk = next(chunk_iter, None)
                nxt_future = (
                    prefetch_exec.submit(_prepare_batch, next_chunk)
                    if next_chunk is not None
                    else None
                )
                loaded, canvas, metas, prep_ms = cur_future.result()
                t_start = time.perf_counter()
                t_det = time.perf_counter()
                batch_dets = self.detector.detect_preletterboxed_batch(
                    loaded, canvas, metas, conf_threshold=detect_conf
                )
                detect_ms = ((time.perf_counter() - t_det) * 1000.0) / len(loaded)
                preds = self._run_stages_after_detection(
                    images_np=loaded,
                    batch_detections=batch_dets,
                    preprocess_ms=prep_ms,
                    detect_ms=detect_ms,
                    top_k=k,
                    t_start=t_start,
                    conf_threshold=conf_threshold,
                )
                yield from preds
                if nxt_future is None:
                    break
                cur_future = nxt_future
        finally:
            prefetch_exec.shutdown(wait=False)

    def process_image(
        self,
        image: ImageInput,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    ) -> dict:
        return self.analyze(image, conf_threshold=conf_threshold).to_legacy_dict()
