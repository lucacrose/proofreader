from __future__ import annotations

import io
import json
from pathlib import Path
import time
from typing import Optional, Union
import warnings

import cv2
import numpy as np

from .assets import AssetManager
from .config import CANDIDATE_POOL_K, DEFAULT_CONF_THRESHOLD, DEFAULT_TOP_K
from .pipeline.detector import ONNXDetector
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
        bundle_mgr = AssetManager(bundle_dir=bundle_dir)
        self.assets = bundle_mgr.ensure_bundle(
            precision=self.backend.selection.bundle_precision
        )

        self.detector = ONNXDetector(self.assets.detector_path, self.backend)

        # Prevent FP16 models from running on CPU fallback when GPU EP init fails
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
                self.detector = ONNXDetector(self.assets.detector_path, self.backend)

        self.item_db: list[dict] = json.loads(
            self.assets.item_database_path.read_text(encoding="utf-8")
        )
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

    def _make_robux(
        self, side_name: str, rbox: Optional[ResolvedRobuxBox], ocr_robux_map: dict[str, OCRTextResult]
    ) -> Optional[RobuxPrediction]:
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

    def _run_stages_after_detection(
        self,
        images_np: list[np.ndarray],
        batch_detections: list[list[Detection]],
        preprocess_ms: float,
        detect_ms: float,
        top_k: int,
        t_start: float,
    ) -> list[TradePrediction]:
        n = len(images_np)

        # Stage 1b: Spatial layout resolution per image
        t0 = time.perf_counter()
        layouts: list[ResolvedTradeLayout] = []
        cards_by_img: list[list[tuple[str, int, ResolvedCard]]] = []
        for img_np, dets in zip(images_np, batch_detections):
            img_h, img_w = img_np.shape[:2]
            layout = self.resolver.resolve(dets, image_size=(img_w, img_h))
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
        for img_idx, (img_np, cards) in enumerate(zip(images_np, cards_by_img)):
            for side_name, idx, rc in cards:
                if rc.thumb is not None:
                    crop = self._safe_crop(img_np, rc.thumb.bbox_xyxy, pad=0)
                    if crop is not None:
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
                if self.fusion.passes_fastpath(vis):
                    continue
                ocr_triggered_by_img[img_idx].add(key)
                if rc.name is not None:
                    crop = self._safe_crop(img_np, rc.name.bbox_xyxy, pad=2)
                    if crop is not None:
                        all_name_crops.append(crop)
                        all_name_keys.append((img_idx, side_name, idx))

        all_robux_crops: list[np.ndarray] = []
        all_robux_keys: list[tuple[int, str]] = []
        for img_idx, (img_np, layout) in enumerate(zip(images_np, layouts)):
            for side_name, rbox in (
                ("outgoing", layout.outgoing_robux),
                ("incoming", layout.incoming_robux),
            ):
                if rbox is not None and rbox.value is not None:
                    crop = self._safe_crop(img_np, rbox.value.bbox_xyxy, pad=2)
                    if crop is not None:
                        all_robux_crops.append(crop)
                        all_robux_keys.append((img_idx, side_name))

        ocr_items_by_img: list[dict[tuple[str, int], OCRTextResult]] = [{} for _ in range(n)]
        ocr_robux_by_img: list[dict[str, OCRTextResult]] = [{} for _ in range(n)]
        if all_name_crops or all_robux_crops:
            item_res, robux_res = self.ocr.recognize_batch(all_name_crops, all_robux_crops)
            for (img_idx, side_name, card_idx), res in zip(all_name_keys, item_res):
                ocr_items_by_img[img_idx][(side_name, card_idx)] = res
            for (img_idx, side_name), res in zip(all_robux_keys, robux_res):
                ocr_robux_by_img[img_idx][side_name] = res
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
            for side_name, idx, rc in cards:
                key = (side_name, idx)
                ocr_res = ocr_item_map.get(key)
                pred_item = self.fusion.fuse_item(
                    det_confidence=rc.card.confidence,
                    card_bbox=rc.card.bbox_xyxy,
                    thumb_bbox=rc.thumb.bbox_xyxy if rc.thumb else None,
                    name_bbox=rc.name.bbox_xyxy if rc.name else None,
                    visual=vis_map.get(key),
                    ocr_raw_text=ocr_res.text if ocr_res else None,
                    ocr_confidence=ocr_res.confidence if ocr_res else None,
                    ocr_triggered=(key in triggered_keys),
                    top_k=top_k,
                )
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
                    detections=batch_detections[img_idx],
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

        t0 = time.perf_counter()
        detections = self.detector.detect(image_np, conf_threshold=conf_threshold)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        return self._run_stages_after_detection(
            images_np=[image_np],
            batch_detections=[detections],
            preprocess_ms=preprocess_ms,
            detect_ms=detect_ms,
            top_k=k,
            t_start=t_start,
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

        t_start = time.perf_counter()
        t0 = time.perf_counter()
        loaded = [load_image(img) for img in images]
        preprocess_ms = ((time.perf_counter() - t0) * 1000.0) / n

        t0 = time.perf_counter()
        batch_dets = self.detector.detect_batch(loaded, conf_threshold=conf_threshold)
        detect_ms = ((time.perf_counter() - t0) * 1000.0) / n

        return self._run_stages_after_detection(
            images_np=loaded,
            batch_detections=batch_dets,
            preprocess_ms=preprocess_ms,
            detect_ms=detect_ms,
            top_k=k,
            t_start=t_start,
        )

    def process_image(
        self,
        image: ImageInput,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    ) -> dict:
        return self.analyze(image, conf_threshold=conf_threshold).to_legacy_dict()
