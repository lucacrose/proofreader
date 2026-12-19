from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
from rapidfuzz import fuzz, process, utils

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
    # Weights for 3-feat [log(p_vis), c_vis, r_ocr*p_ocr] or 7-feat Phase C fusion
    weights: list[float] = field(default_factory=lambda: [1.0, 2.5, 4.5])
    bias: float = 0.0

    @classmethod
    def from_json(cls, path: Path) -> "FusionConfig":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_weights = [float(w) for w in data.get("weights", [1.0, 2.5, 4.5])]
        if len(raw_weights) >= 7:
            weights = raw_weights[:7]
        elif len(raw_weights) >= 3:
            weights = raw_weights[:3]
        else:
            weights = [1.0, 2.5, 4.5]
        return cls(
            fastpath_prob=float(data.get("fastpath_prob", FASTPATH_PROB_THRESHOLD)),
            fastpath_cosine=float(data.get("fastpath_cosine", FASTPATH_COSINE_THRESHOLD)),
            fastpath_margin=float(data.get("fastpath_margin", FASTPATH_MARGIN_THRESHOLD)),
            min_acceptance_confidence=float(
                data.get("min_acceptance_confidence", MIN_ACCEPTANCE_CONFIDENCE)
            ),
            ood_cosine_threshold=float(data.get("ood_cosine_threshold", OOD_COSINE_THRESHOLD)),
            ood_ocr_threshold=float(data.get("ood_ocr_threshold", OOD_OCR_THRESHOLD)),
            weights=weights,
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
            "weights": list(self.weights),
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
        self.proc_name_by_id = {
            int(item["id"]): utils.default_process(str(item["name"])) for item in item_db
        }
        self.name_to_ids: dict[str, list[int]] = {}
        self.item_names: list[str] = []
        self._norm_names: list[str] = []
        self._trigram_index: dict[str, list[int]] = {}
        for item in item_db:
            name = str(item["name"])
            iid = int(item["id"])
            idx = len(self.item_names)
            self.item_names.append(name)
            norm = utils.default_process(name)
            self._norm_names.append(norm)
            self.name_to_ids.setdefault(name.lower().strip(), []).append(iid)
            padded = f"  {norm}  "
            for gram in {padded[i : i + 3] for i in range(max(0, len(padded) - 2))}:
                self._trigram_index.setdefault(gram, []).append(idx)

    def passes_fastpath(self, visual: Optional[VisualMatchResult]) -> bool:
        if visual is None or not visual.top_k_ids:
            return False
        return (
            visual.top_k_probs[0] >= self.config.fastpath_prob
            and visual.top_k_cosines[0] >= self.config.fastpath_cosine
            and visual.visual_margin >= self.config.fastpath_margin
        )

    @staticmethod
    def _parse_ocr_query(raw_text: str) -> tuple[str, bool]:
        stripped = raw_text.rstrip()
        is_truncated = stripped.endswith(("...", "..", "."))
        base = stripped.rstrip(". ").strip() if is_truncated else stripped.strip()
        cleaned = utils.default_process(base)
        return cleaned, is_truncated

    @staticmethod
    def _score_ocr_components(cleaned_ocr: str, is_truncated: bool, cand_proc: str) -> tuple[float, float]:
        if not cleaned_ocr or not cand_proc:
            return 0.0, 0.0
        if cleaned_ocr == cand_proc:
            return 1.0, 1.0
        # QRatio + token_sort_ratio avoids WRatio's 85.5 partial_token_set ties across shared words
        q_sc = float(fuzz.QRatio(cleaned_ocr, cand_proc)) / 100.0
        ts_sc = float(fuzz.token_sort_ratio(cleaned_ocr, cand_proc)) / 100.0
        full_base = 0.70 * q_sc + 0.30 * ts_sc
        prefix_score = full_base
        if len(cleaned_ocr) >= 4 and cand_proc.startswith(cleaned_ocr + " "):
            # Clean word-prefix match when wrapped/trailing words are missing
            full_base = max(full_base, 0.78)
            prefix_score = max(prefix_score, 0.86)
        if is_truncated and len(cleaned_ocr) >= 4 and len(cand_proc) >= len(cleaned_ocr):
            prefix_exact = float(fuzz.ratio(cleaned_ocr, cand_proc[: len(cleaned_ocr)])) / 100.0
            window = cand_proc[: min(len(cand_proc), len(cleaned_ocr) + 2)]
            prefix_sloppy = float(fuzz.partial_ratio(cleaned_ocr, window)) / 100.0
            prefix_sim = max(prefix_exact, 0.96 * prefix_sloppy)
            if prefix_sim >= 0.80:
                prefix_score = max(prefix_score, 0.98 * prefix_sim)
        return full_base, prefix_score

    @staticmethod
    def _score_ocr_against_name(cleaned_ocr: str, is_truncated: bool, cand_proc: str) -> float:
        full_base, prefix_score = MultimodalFusion._score_ocr_components(cleaned_ocr, is_truncated, cand_proc)
        return max(full_base, prefix_score)

    def _trigram_shortlist(self, cleaned_ocr: str, pre_k: int) -> list[int]:
        if len(cleaned_ocr) < 3 or len(self.item_names) <= pre_k:
            return list(range(len(self.item_names)))
        padded = f"  {cleaned_ocr}  "
        grams = {padded[i : i + 3] for i in range(max(0, len(padded) - 2))}
        counts: dict[int, int] = {}
        for g in grams:
            for idx in self._trigram_index.get(g, ()):
                counts[idx] = counts.get(idx, 0) + 1
        if len(counts) < 8:
            return list(range(len(self.item_names)))
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:pre_k]
        return [idx for idx, _ in ranked]

    def ocr_top_k(self, raw_text: str, limit: int = CANDIDATE_POOL_K) -> list[tuple[int, float]]:
        cleaned = raw_text.strip()
        if len(cleaned) < 2 or not self.item_names:
            return []

        cleaned_proc, is_truncated = self._parse_ocr_query(cleaned)
        scores_by_id: dict[int, float] = {}
        direct_key = cleaned.rstrip(". ").strip().lower() if is_truncated else cleaned.lower()
        for iid in self.name_to_ids.get(direct_key, []):
            scores_by_id[iid] = 1.0

        pre_k = max(64, limit * 2)
        shortlist_idxs = self._trigram_shortlist(cleaned_proc, pre_k=pre_k)
        shortlist_norms = [self._norm_names[idx] for idx in shortlist_idxs]
        # Score pre-normalized shortlist directly with processor=None (avoids double default_process)
        extract_limit = max(limit, min(len(shortlist_idxs), pre_k)) if is_truncated else limit
        matches = process.extract(
            cleaned_proc,
            shortlist_norms,
            scorer=fuzz.QRatio,
            processor=None,
            limit=extract_limit,
        )
        for cand_proc, _score, pos in matches:
            orig_idx = shortlist_idxs[pos]
            name = self.item_names[orig_idx]
            norm_score = self._score_ocr_against_name(cleaned_proc, is_truncated, cand_proc)
            for iid in self.name_to_ids.get(name.lower().strip(), []):
                scores_by_id[iid] = max(scores_by_id.get(iid, 0.0), norm_score)

        ranked = sorted(scores_by_id.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:limit]

    @staticmethod
    def prepare_ocr_queries(
        ocr_raw_text: Optional[str],
        ocr_hypotheses: Optional[list[tuple[str, float]]] = None,
    ) -> list[tuple[str, float]]:
        query_hyps: list[tuple[str, float]] = []
        seen_q: set[str] = set()
        if ocr_raw_text and ocr_raw_text.strip():
            qt = ocr_raw_text.strip()
            query_hyps.append((qt, 1.0))
            seen_q.add(qt.lower())
        if ocr_hypotheses:
            for ht, hp in ocr_hypotheses[:3]:
                hts = ht.strip()
                if hts and hts.lower() not in seen_q and float(hp) >= 0.25:
                    seen_q.add(hts.lower())
                    query_hyps.append((hts, float(min(1.0, hp))))
        return query_hyps

    def build_ocr_map(
        self, query_hyps: list[tuple[str, float]], limit: int = CANDIDATE_POOL_K
    ) -> dict[int, float]:
        ocr_map: dict[int, float] = {}
        for q_txt, q_prob in query_hyps:
            hyp_scale = 0.75 + 0.25 * q_prob
            for cid, score in self.ocr_top_k(q_txt, limit=limit):
                scaled = float(score) * hyp_scale if q_prob < 0.999 else float(score)
                ocr_map[cid] = max(ocr_map.get(cid, 0.0), scaled)
        return ocr_map

    def score_candidate_ocr_details(
        self, cid: int, parsed_hyps: list[tuple[str, bool, float]]
    ) -> tuple[Optional[float], float, float]:
        """Return (combined_ocr_score, prefix_score, beam_exact_prob) across OCR hypotheses."""
        if not parsed_hyps:
            return None, 0.0, 0.0
        cand_proc = self.proc_name_by_id.get(cid, "")
        if not cand_proc:
            return None, 0.0, 0.0
        best_h = 0.0
        best_prefix = 0.0
        best_beam = 0.0
        for h_proc, h_trunc, h_prob in parsed_hyps:
            scale = (0.75 + 0.25 * h_prob) if h_prob < 0.999 else 1.0
            full_sc, pref_sc = self._score_ocr_components(h_proc, h_trunc, cand_proc)
            best_h = max(best_h, max(full_sc, pref_sc) * scale)
            best_prefix = max(best_prefix, pref_sc * scale)
            if h_proc == cand_proc or (h_trunc and len(h_proc) >= 5 and cand_proc.startswith(h_proc)):
                best_beam = max(best_beam, float(h_prob))
        return best_h, best_prefix, best_beam

    def score_candidate_ocr(
        self, cid: int, parsed_hyps: list[tuple[str, bool, float]]
    ) -> Optional[float]:
        sc, _, _ = self.score_candidate_ocr_details(cid, parsed_hyps)
        return sc

    @staticmethod
    def build_feature_vector(
        visual_prob: Optional[float],
        visual_cosine: Optional[float],
        ocr_score: Optional[float],
        ocr_conf: float,
        num_classes: int,
        *,
        visual_margin: float = 0.0,
        is_top_visual: bool = False,
        ocr_prefix_score: Optional[float] = None,
        ocr_beam_prob: float = 0.0,
        thumb_is_real: bool = True,
        num_features: int = 3,
    ) -> list[float]:
        eps = 1e-6
        p_vis = visual_prob if visual_prob is not None else (1.0 / max(1, num_classes))
        log_p_vis = math.log(max(p_vis, eps))
        c_vis = float(visual_cosine) if visual_cosine is not None else 0.0
        conf = max(0.0, min(1.0, float(ocr_conf)))
        r_ocr = float(ocr_score or 0.0) * conf
        if num_features < 7:
            return [log_p_vis, c_vis, r_ocr]
        r_pref = float(ocr_prefix_score if ocr_prefix_score is not None else (ocr_score or 0.0)) * conf
        vis_bonus = float(visual_margin) if is_top_visual else 0.0
        beam_feat = float(ocr_beam_prob) * conf
        synth_discount = (-log_p_vis) if (visual_prob is not None and not thumb_is_real) else 0.0
        return [
            log_p_vis,
            c_vis,
            vis_bonus,
            r_ocr,
            r_pref,
            beam_feat,
            synth_discount,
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
        ocr_hypotheses: Optional[list[tuple[str, float]]] = None,
        thumb_confidence: float = 1.0,
    ) -> ItemPrediction:
        has_thumb = thumb_bbox is not None and visual is not None and len(visual.top_k_ids) > 0
        thumb_is_real = has_thumb and (thumb_confidence > 0.0)
        has_name = name_bbox is not None and bool(ocr_raw_text and ocr_raw_text.strip())

        if not ocr_triggered and thumb_is_real and self.passes_fastpath(visual):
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

        query_hyps = self.prepare_ocr_queries(ocr_raw_text, ocr_hypotheses)
        ocr_map = (
            self.build_ocr_map(query_hyps, limit=CANDIDATE_POOL_K)
            if (ocr_triggered and query_hyps)
            else {}
        )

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
        parsed_hyps = [
            (*self._parse_ocr_query(qt), qp)
            for qt, qp in query_hyps
        ] if has_name else []
        n_feats = 7 if len(self.config.weights) >= 7 else 3
        w = np.asarray(self.config.weights[:n_feats], dtype=np.float64)
        b = float(self.config.bias)
        top_vis_id = visual.top_k_ids[0] if (has_thumb and visual is not None and visual.top_k_ids) else None
        vis_margin = float(visual.visual_margin) if (has_thumb and visual is not None) else 0.0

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

            if parsed_hyps:
                o_score, o_pref, o_beam = self.score_candidate_ocr_details(cid, parsed_hyps)
                map_sc = ocr_map.get(cid)
                if map_sc is not None and (o_score is None or map_sc > o_score):
                    o_score = map_sc
            else:
                o_score = ocr_map.get(cid)
                o_pref = o_score or 0.0
                o_beam = 0.0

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
                    num_classes=self.num_classes,
                    visual_margin=vis_margin,
                    is_top_visual=(cid == top_vis_id),
                    ocr_prefix_score=o_pref,
                    ocr_beam_prob=o_beam,
                    thumb_is_real=thumb_is_real,
                    num_features=n_feats,
                ),
                dtype=np.float64,
            )
            logit = float(np.dot(w, feats) + b)
            cand_entries.append((logit, cid, v_prob, v_cos, o_score))

        # Normalize strictly over candidates; scale down confidence cleanly when out-of-distribution
        eff_cos = max_cos if thumb_is_real else (max_cos * 0.75)
        include_ood = (
            (not has_thumb or eff_cos < self.config.ood_cosine_threshold)
            and (not has_name or max_ocr < self.config.ood_ocr_threshold)
        )

        logits = np.asarray([row[0] for row in cand_entries], dtype=np.float64)
        logits_shifted = logits - np.max(logits)
        exp_vals = np.exp(logits_shifted)
        probs = exp_vals / np.sum(exp_vals)

        if include_ood:
            cos_ratio = (
                max(0.0, max_cos) / max(1e-6, self.config.ood_cosine_threshold)
                if has_thumb
                else 0.0
            )
            ocr_ratio = (
                max(0.0, max_ocr) / max(1e-6, self.config.ood_ocr_threshold)
                if has_name
                else 0.0
            )
            ood_scale = max(0.0, min(1.0, max(cos_ratio, ocr_ratio)))
            probs = probs * ood_scale

        paired = [
            (float(probs[idx]), cid, v_prob, v_cos, o_score)
            for idx, (_, cid, v_prob, v_cos, o_score) in enumerate(cand_entries)
        ]
        paired.sort(key=lambda x: (-x[0], x[1]))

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
        min_ocr_only_score = max(self.config.ood_ocr_threshold, 0.60)
        if include_ood or top_conf < self.config.min_acceptance_confidence:
            source: DecisionSource = "unresolved"
        elif has_thumb and (ocr_map or (has_name and ocr_triggered)):
            source = "multimodal_fusion"
        elif has_thumb:
            source = "visual_only"
        elif (ocr_map or (has_name and ocr_triggered)) and max_ocr >= min_ocr_only_score:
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
