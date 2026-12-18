from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
from rapidfuzz import process, utils

from ..config import (
    CANDIDATE_POOL_K,
    FASTPATH_COSINE_THRESHOLD,
    FASTPATH_MARGIN_THRESHOLD,
    FASTPATH_PROB_THRESHOLD,
    MIN_ACCEPTANCE_CONFIDENCE,
    OOD_COSINE_THRESHOLD,
    OOD_OCR_THRESHOLD,
)
from ..schema import DecisionSource, ItemCandidate, ItemPrediction


@dataclass
class FusionConfig:
    fastpath_prob: float = FASTPATH_PROB_THRESHOLD
    fastpath_cosine: float = FASTPATH_COSINE_THRESHOLD
    fastpath_margin: float = FASTPATH_MARGIN_THRESHOLD
    min_acceptance_confidence: float = MIN_ACCEPTANCE_CONFIDENCE
    ood_cosine_threshold: float = OOD_COSINE_THRESHOLD
    ood_ocr_threshold: float = OOD_OCR_THRESHOLD
    ood_logit: float = -2.0
    # Weights for [log(P_vis + eps), c_i, r_i * p_ocr, I[has_thumb], I[has_name]]
    weights: list[float] = field(default_factory=lambda: [1.0, 2.5, 4.5, 0.25, 0.25])
    bias: float = 0.0

    @classmethod
    def from_json(cls, path: Path) -> "FusionConfig":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            fastpath_prob=float(data.get("fastpath_prob", FASTPATH_PROB_THRESHOLD)),
            fastpath_cosine=float(data.get("fastpath_cosine", FASTPATH_COSINE_THRESHOLD)),
            fastpath_margin=float(data.get("fastpath_margin", FASTPATH_MARGIN_THRESHOLD)),
            min_acceptance_confidence=float(
                data.get("min_acceptance_confidence", MIN_ACCEPTANCE_CONFIDENCE)
            ),
            ood_cosine_threshold=float(data.get("ood_cosine_threshold", OOD_COSINE_THRESHOLD)),
            ood_ocr_threshold=float(data.get("ood_ocr_threshold", OOD_OCR_THRESHOLD)),
            ood_logit=float(data.get("ood_logit", -2.0)),
            weights=[float(w) for w in data.get("weights", [1.0, 2.5, 4.5, 0.25, 0.25])],
            bias=float(data.get("bias", 0.0)),
        )

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fastpath_prob": self.fastpath_prob,
            "fastpath_cosine": self.fastpath_cosine,
            "fastpath_margin": self.fastpath_margin,
            "min_acceptance_confidence": self.min_acceptance_confidence,
            "ood_cosine_threshold": self.ood_cosine_threshold,
            "ood_ocr_threshold": self.ood_ocr_threshold,
            "ood_logit": self.ood_logit,
            "weights": self.weights,
            "bias": self.bias,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@dataclass
class VisualMatchResult:
    top_k_ids: list[int]
    top_k_probs: list[float]
    top_k_cosines: list[float]
    visual_margin: float
    full_probs: Optional[np.ndarray] = None
    full_cosines: Optional[np.ndarray] = None


class MultimodalFusion:
    """Combines calibrated visual top-K candidates with OCR fuzzy top-K candidates."""

    def __init__(
        self,
        item_db: list[dict],
        id_to_index: dict[int, int],
        config: Optional[FusionConfig] = None,
    ):
        self.config = config or FusionConfig()
        self.id_to_index = id_to_index
        self.num_classes = max(1, len(id_to_index))
        self.id_to_name = {int(item["id"]): str(item["name"]) for item in item_db}
        self.name_to_ids: dict[str, list[int]] = {}
        self.item_names: list[str] = []
        for item in item_db:
            name = str(item["name"])
            iid = int(item["id"])
            self.item_names.append(name)
            self.name_to_ids.setdefault(name.lower().strip(), []).append(iid)

    def passes_fastpath(self, visual: Optional[VisualMatchResult]) -> bool:
        if visual is None or not visual.top_k_ids:
            return False
        return (
            visual.top_k_probs[0] >= self.config.fastpath_prob
            and visual.top_k_cosines[0] >= self.config.fastpath_cosine
            and visual.visual_margin >= self.config.fastpath_margin
        )

    def ocr_top_k(self, raw_text: str, limit: int = CANDIDATE_POOL_K) -> list[tuple[int, float]]:
        cleaned = raw_text.strip()
        if len(cleaned) < 2 or not self.item_names:
            return []

        scores_by_id: dict[int, float] = {}
        direct_ids = self.name_to_ids.get(cleaned.lower(), [])
        for iid in direct_ids:
            scores_by_id[iid] = 1.0

        matches = process.extract(
            cleaned,
            self.item_names,
            processor=utils.default_process,
            limit=limit,
        )
        for name, score, _ in matches:
            norm_score = float(score) / 100.0
            for iid in self.name_to_ids.get(name.lower().strip(), []):
                scores_by_id[iid] = max(scores_by_id.get(iid, 0.0), norm_score)

        ranked = sorted(scores_by_id.items(), key=lambda x: x[1], reverse=True)
        return ranked[:limit]

    @staticmethod
    def build_feature_vector(
        visual_prob: Optional[float],
        visual_cosine: Optional[float],
        ocr_score: Optional[float],
        ocr_conf: float,
        has_thumb: bool,
        has_name: bool,
        num_classes: int,
    ) -> list[float]:
        eps = 1e-6
        p_vis = visual_prob if visual_prob is not None else (1.0 / max(1, num_classes))
        c_vis = visual_cosine if visual_cosine is not None else 0.0
        r_ocr = (ocr_score or 0.0) * max(0.0, min(1.0, ocr_conf))
        return [
            math.log(max(p_vis, eps) + eps),
            float(c_vis),
            float(r_ocr),
            1.0 if has_thumb else 0.0,
            1.0 if has_name else 0.0,
        ]

    def fuse_item(
        self,
        *,
        det_confidence: float,
        card_bbox: tuple[int, int, int, int],
        thumb_bbox: Optional[tuple[int, int, int, int]],
        name_bbox: Optional[tuple[int, int, int, int]],
        visual: Optional[VisualMatchResult],
        ocr_raw_text: Optional[str],
        ocr_confidence: Optional[float],
        ocr_triggered: bool,
        top_k: int = 3,
    ) -> ItemPrediction:
        has_thumb = thumb_bbox is not None and visual is not None and len(visual.top_k_ids) > 0
        has_name = name_bbox is not None and bool(ocr_raw_text and ocr_raw_text.strip())

        if not ocr_triggered and self.passes_fastpath(visual):
            assert visual is not None
            cands = [
                ItemCandidate(
                    id=cid,
                    name=self.id_to_name.get(cid, "Unknown"),
                    confidence=float(prob),
                    visual_prob=float(prob),
                    visual_cosine=float(cos),
                    ocr_score=None,
                )
                for cid, prob, cos in zip(
                    visual.top_k_ids[:top_k],
                    visual.top_k_probs[:top_k],
                    visual.top_k_cosines[:top_k],
                )
            ]
            return ItemPrediction(
                top_k=cands,
                det_confidence=det_confidence,
                card_bbox=card_bbox,
                thumb_bbox=thumb_bbox,
                name_bbox=name_bbox,
                visual_margin=visual.visual_margin,
                ocr_triggered=False,
                ocr_raw_text=None,
                ocr_confidence=None,
                decision_source="visual_fastpath",
            )

        vis_map: dict[int, tuple[float, float]] = {}
        if has_thumb and visual is not None:
            for cid, prob, cos in zip(
                visual.top_k_ids[:CANDIDATE_POOL_K],
                visual.top_k_probs[:CANDIDATE_POOL_K],
                visual.top_k_cosines[:CANDIDATE_POOL_K],
            ):
                vis_map[cid] = (float(prob), float(cos))

        ocr_map: dict[int, float] = {}
        if ocr_triggered and ocr_raw_text:
            for cid, score in self.ocr_top_k(ocr_raw_text, limit=CANDIDATE_POOL_K):
                ocr_map[cid] = score

        pool_ids = list(dict.fromkeys(list(vis_map.keys()) + list(ocr_map.keys())))
        if not pool_ids:
            return ItemPrediction(
                top_k=[],
                det_confidence=det_confidence,
                card_bbox=card_bbox,
                thumb_bbox=thumb_bbox,
                name_bbox=name_bbox,
                visual_margin=visual.visual_margin if visual else None,
                ocr_triggered=ocr_triggered,
                ocr_raw_text=ocr_raw_text,
                ocr_confidence=ocr_confidence,
                decision_source="unresolved",
            )

        p_ocr = float(ocr_confidence) if ocr_confidence is not None else 0.0
        w = np.asarray(self.config.weights, dtype=np.float64)
        b = float(self.config.bias)

        cand_entries: list[tuple[float, int, Optional[float], Optional[float], Optional[float]]] = []
        max_cos = -1.0
        max_ocr = 0.0

        for cid in pool_ids:
            v_prob: Optional[float] = None
            v_cos: Optional[float] = None
            if cid in vis_map:
                v_prob, v_cos = vis_map[cid]
            elif has_thumb and visual is not None and visual.full_probs is not None and visual.full_cosines is not None:
                bank_idx = self.id_to_index.get(cid)
                if bank_idx is not None:
                    v_prob = float(visual.full_probs[bank_idx])
                    v_cos = float(visual.full_cosines[bank_idx])

            o_score = ocr_map.get(cid)
            if v_cos is not None:
                max_cos = max(max_cos, v_cos)
            if o_score is not None:
                max_ocr = max(max_ocr, o_score)

            feats = np.asarray(
                self.build_feature_vector(
                    visual_prob=v_prob,
                    visual_cosine=v_cos,
                    ocr_score=o_score,
                    ocr_conf=p_ocr,
                    has_thumb=has_thumb,
                    has_name=has_name,
                    num_classes=self.num_classes,
                ),
                dtype=np.float64,
            )
            logit = float(np.dot(w, feats) + b)
            cand_entries.append((logit, cid, v_prob, v_cos, o_score))

        # Explicit out-of-distribution residual when both visual cosine and OCR similarity are weak
        include_ood = (
            (not has_thumb or max_cos < self.config.ood_cosine_threshold)
            and (not has_name or max_ocr < self.config.ood_ocr_threshold)
        )

        logits = np.asarray([row[0] for row in cand_entries], dtype=np.float64)
        if include_ood:
            logits_with_ood = np.append(logits, self.config.ood_logit)
        else:
            logits_with_ood = logits

        logits_shifted = logits_with_ood - np.max(logits_with_ood)
        exp_vals = np.exp(logits_shifted)
        probs = exp_vals / np.sum(exp_vals)

        paired = [
            (float(probs[idx]), cid, v_prob, v_cos, o_score)
            for idx, (_, cid, v_prob, v_cos, o_score) in enumerate(cand_entries)
        ]
        paired.sort(key=lambda x: x[0], reverse=True)

        candidates = [
            ItemCandidate(
                id=cid,
                name=self.id_to_name.get(cid, "Unknown"),
                confidence=prob,
                visual_prob=v_prob,
                visual_cosine=v_cos,
                ocr_score=o_score,
            )
            for prob, cid, v_prob, v_cos, o_score in paired[:top_k]
        ]

        top_conf = candidates[0].confidence if candidates else 0.0
        ood_prob = float(probs[-1]) if include_ood else 0.0
        if top_conf < self.config.min_acceptance_confidence or (include_ood and ood_prob > top_conf):
            source: DecisionSource = "unresolved"
        elif has_thumb and ocr_map:
            source = "multimodal_fusion"
        elif has_thumb:
            source = "visual_only"
        elif ocr_map:
            source = "ocr_only"
        else:
            source = "unresolved"

        return ItemPrediction(
            top_k=candidates,
            det_confidence=det_confidence,
            card_bbox=card_bbox,
            thumb_bbox=thumb_bbox,
            name_bbox=name_bbox,
            visual_margin=visual.visual_margin if visual else None,
            ocr_triggered=ocr_triggered,
            ocr_raw_text=ocr_raw_text,
            ocr_confidence=ocr_confidence,
            decision_source=source,
        )
