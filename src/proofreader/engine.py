from __future__ import annotations

import io
import json
from pathlib import Path
import time
from typing import Optional, Union

import cv2
import numpy as np

from .assets import AssetManager
from .config import CANDIDATE_POOL_K, DEFAULT_CONF_THRESHOLD, DEFAULT_TOP_K
from .pipeline.detector import ONNXDetector
from .pipeline.embedder import VisualEmbedder
from .pipeline.fusion import FusionConfig, MultimodalFusion, VisualMatchResult
from .pipeline.ocr import ONNXTextRecognizer, OCRTextResult
from .pipeline.resolver import ResolvedCard, ResolvedRobuxBox, SpatialResolver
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


def load_image(image: ImageInput) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image

    if isinstance(image, io.BytesIO):
        image = image.getvalue()

    if isinstance(image, bytes):
        nparr = np.frombuffer(image, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image from bytes")
        return img

    image_str = str(image)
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
    ):
        self.default_top_k = top_k
        self.backend = RuntimeBackend(device=device, precision=precision)
        self.assets = AssetManager(bundle_dir=bundle_dir).ensure_bundle(
            precision=self.backend.selection.bundle_precision
        )

        self.item_db: list[dict] = json.loads(
            self.assets.item_database_path.read_text(encoding="utf-8")
        )
        self.detector = ONNXDetector(self.assets.detector_path, self.backend)
        self.resolver = SpatialResolver()
        self.embedder = VisualEmbedder(
            self.assets.embedder_path, self.assets.prototypes_path, self.backend
        )
        self.ocr = ONNXTextRecognizer(
            self.assets.ocr_rec_path, self.assets.ocr_vocab_path, self.backend
        )
        fusion_cfg = FusionConfig.from_json(self.assets.fusion_config_path)
        self.fusion = MultimodalFusion(
            item_db=self.item_db,
            id_to_index=self.embedder.id_to_index,
            config=fusion_cfg,
        )
        self.provider = self.detector.provider
        self.model_version = self.assets.model_version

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

    def _run_after_detection(
        self,
        image_np: np.ndarray,
        detections: list[Detection],
        preprocess_ms: float,
        detect_ms: float,
        top_k: int,
        t_start: float,
    ) -> TradePrediction:
        img_h, img_w = image_np.shape[:2]

        t0 = time.perf_counter()
        layout = self.resolver.resolve(detections, image_size=(img_w, img_h))
        resolve_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Batch visual embedding over all detected thumbnails
        t0 = time.perf_counter()
        all_cards: list[tuple[str, int, ResolvedCard]] = []
        thumb_crops: list[np.ndarray] = []
        thumb_targets: list[tuple[str, int]] = []

        for side_name, card_list in (
            ("outgoing", layout.outgoing_cards),
            ("incoming", layout.incoming_cards),
        ):
            for idx, rc in enumerate(card_list):
                all_cards.append((side_name, idx, rc))
                if rc.thumb is not None:
                    crop = self._safe_crop(image_np, rc.thumb.bbox_xyxy, pad=0)
                    if crop is not None:
                        thumb_crops.append(crop)
                        thumb_targets.append((side_name, idx))

        visual_results: dict[tuple[str, int], VisualMatchResult] = {}
        if thumb_crops:
            matched = self.embedder.match_crops(
                thumb_crops, top_k=max(CANDIDATE_POOL_K, top_k), return_full=True
            )
            for key, res in zip(thumb_targets, matched):
                visual_results[key] = res
        embed_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 3: Recognition-only STR for items failing fast-path + Robux values
        t0 = time.perf_counter()
        name_crops: list[np.ndarray] = []
        name_keys: list[tuple[str, int]] = []
        ocr_triggered_keys: set[tuple[str, int]] = set()

        for side_name, idx, rc in all_cards:
            key = (side_name, idx)
            vis = visual_results.get(key)
            if self.fusion.passes_fastpath(vis):
                continue
            ocr_triggered_keys.add(key)
            if rc.name is not None:
                crop = self._safe_crop(image_np, rc.name.bbox_xyxy, pad=2)
                if crop is not None:
                    name_crops.append(crop)
                    name_keys.append(key)

        robux_crops: list[np.ndarray] = []
        robux_sides: list[str] = []
        for side_name, rbox in (
            ("outgoing", layout.outgoing_robux),
            ("incoming", layout.incoming_robux),
        ):
            if rbox is not None and rbox.value is not None:
                crop = self._safe_crop(image_np, rbox.value.bbox_xyxy, pad=2)
                if crop is not None:
                    robux_crops.append(crop)
                    robux_sides.append(side_name)

        ocr_item_map: dict[tuple[str, int], OCRTextResult] = {}
        ocr_robux_map: dict[str, OCRTextResult] = {}
        if name_crops or robux_crops:
            item_res, robux_res = self.ocr.recognize_batch(name_crops, robux_crops)
            for key, res in zip(name_keys, item_res):
                ocr_item_map[key] = res
            for side_name, res in zip(robux_sides, robux_res):
                ocr_robux_map[side_name] = res
        ocr_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 4: Calibrated multimodal fusion & schema assembly
        t0 = time.perf_counter()
        side_items: dict[str, list[ItemPrediction]] = {"outgoing": [], "incoming": []}
        for side_name, idx, rc in all_cards:
            key = (side_name, idx)
            ocr_res = ocr_item_map.get(key)
            pred_item = self.fusion.fuse_item(
                det_confidence=rc.card.confidence,
                card_bbox=rc.card.bbox_xyxy,
                thumb_bbox=rc.thumb.bbox_xyxy if rc.thumb else None,
                name_bbox=rc.name.bbox_xyxy if rc.name else None,
                visual=visual_results.get(key),
                ocr_raw_text=ocr_res.text if ocr_res else None,
                ocr_confidence=ocr_res.confidence if ocr_res else None,
                ocr_triggered=(key in ocr_triggered_keys),
                top_k=top_k,
            )
            side_items[side_name].append(pred_item)

        def _make_robux(side_name: str, rbox: Optional[ResolvedRobuxBox]) -> Optional[RobuxPrediction]:
            if rbox is None or rbox.value is None:
                return None
            ocr_r = ocr_robux_map.get(side_name)
            raw_text = ocr_r.text if ocr_r else ""
            return RobuxPrediction(
                value=self.ocr.parse_robux_int(raw_text),
                confidence=ocr_r.confidence if ocr_r else 0.0,
                raw_text=raw_text,
                char_confidences=list(ocr_r.char_confidences) if ocr_r else [],
                line_bbox=rbox.line.bbox_xyxy,
                value_bbox=rbox.value.bbox_xyxy,
                det_confidence=rbox.line.confidence,
            )

        outgoing_side = TradeSidePrediction(
            items=side_items["outgoing"],
            robux=_make_robux("outgoing", layout.outgoing_robux),
        )
        incoming_side = TradeSidePrediction(
            items=side_items["incoming"],
            robux=_make_robux("incoming", layout.incoming_robux),
        )
        fusion_ms = (time.perf_counter() - t0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return TradePrediction(
            outgoing=outgoing_side,
            incoming=incoming_side,
            detections=detections,
            split_y=layout.split_y,
            split_method=layout.split_method,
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

        t0 = time.perf_counter()
        detections = self.detector.detect(image_np, conf_threshold=conf_threshold)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        return self._run_after_detection(
            image_np=image_np,
            detections=detections,
            preprocess_ms=preprocess_ms,
            detect_ms=detect_ms,
            top_k=k,
            t_start=t_start,
        )

    def analyze_batch(
        self,
        images: list[ImageInput],
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        top_k: Optional[int] = None,
    ) -> list[TradePrediction]:
        if not images:
            return []
        k = self.default_top_k if top_k is None else top_k

        t_batch_start = time.perf_counter()
        t0 = time.perf_counter()
        loaded = [load_image(img) for img in images]
        preprocess_ms = ((time.perf_counter() - t0) * 1000.0) / len(loaded)

        t0 = time.perf_counter()
        batch_dets = self.detector.detect_batch(loaded, conf_threshold=conf_threshold)
        detect_ms = ((time.perf_counter() - t0) * 1000.0) / len(loaded)

        results: list[TradePrediction] = []
        for img_np, dets in zip(loaded, batch_dets):
            t_item = time.perf_counter()
            pred = self._run_after_detection(
                image_np=img_np,
                detections=dets,
                preprocess_ms=preprocess_ms,
                detect_ms=detect_ms,
                top_k=k,
                t_start=t_item - (preprocess_ms + detect_ms) / 1000.0,
            )
            results.append(pred)
        _ = t_batch_start
        return results

    def process_image(
        self,
        image: ImageInput,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    ) -> dict:
        return self.analyze(image, conf_threshold=conf_threshold).to_legacy_dict()
