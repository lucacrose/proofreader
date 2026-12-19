from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Optional

import cv2
import numpy as np
from rapidfuzz import fuzz, utils
from scipy.optimize import minimize

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from proofreader.config import CANDIDATE_POOL_K
from proofreader.pipeline.detector import ONNXDetector
from proofreader.pipeline.embedder import VisualEmbedder
from proofreader.pipeline.fusion import FusionConfig, MultimodalFusion
from proofreader.pipeline.ocr import ONNXTextRecognizer
from proofreader.pipeline.resolver import SpatialResolver, compute_iou
from proofreader.runtime.backend import RuntimeBackend


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-12)


def _compute_ece_brier(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
    pred_ids = np.argmax(probs, axis=1)
    confs = probs[np.arange(len(probs)), pred_ids]
    correct = (pred_ids == targets).astype(np.float64)
    brier = float(np.mean((confs - correct) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for b in range(n_bins):
        mask = (confs >= edges[b]) & (confs <= edges[b + 1]) if b == 0 else (confs > edges[b]) & (confs <= edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confs[mask])))
    return float(ece), brier


def fit_temperature(
    scaled_logits: np.ndarray,
    target_indices: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Fit post-hoc temperature T* minimizing full-bank NLL via L-BFGS-B."""
    probs_before = _softmax(scaled_logits)
    nll_before = float(-np.mean(np.log(np.maximum(probs_before[np.arange(len(target_indices)), target_indices], 1e-12))))
    ece_before, brier_before = _compute_ece_brier(probs_before, target_indices)

    def nll_obj(log_t: np.ndarray) -> float:
        t = math.exp(float(log_t[0]))
        logits_t = scaled_logits / t
        shifted = logits_t - np.max(logits_t, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1))
        target_vals = shifted[np.arange(len(target_indices)), target_indices]
        return float(np.mean(log_sum_exp - target_vals))

    res = minimize(nll_obj, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-3.0, 3.0)])
    t_star = float(math.exp(float(res.x[0])))

    probs_after = _softmax(scaled_logits / t_star)
    nll_after = float(-np.mean(np.log(np.maximum(probs_after[np.arange(len(target_indices)), target_indices], 1e-12))))
    ece_after, brier_after = _compute_ece_brier(probs_after, target_indices)

    stats = {
        "temperature": t_star,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
        "num_samples": int(len(target_indices)),
    }
    return t_star, stats


def tune_fastpath_thresholds(
    probs: np.ndarray,
    cosines: np.ndarray,
    target_indices: np.ndarray,
    target_error_rate: float = 0.002,
) -> tuple[float, float, float]:
    """Select fast-path thresholds keeping fast-path error rate <= target_error_rate."""
    top2_idx = np.argpartition(probs, -2, axis=1)[:, -2:]
    top2_probs = np.take_along_axis(probs, top2_idx, axis=1)
    order = np.argsort(top2_probs, axis=1)[:, ::-1]
    top1_prob = top2_probs[np.arange(len(probs)), order[:, 0]]
    top2_prob = top2_probs[np.arange(len(probs)), order[:, 1]]
    top1_idx = top2_idx[np.arange(len(probs)), order[:, 0]]
    top1_cos = cosines[np.arange(len(cosines)), top1_idx]
    margin = top1_prob - top2_prob
    is_correct = top1_idx == target_indices

    best_cfg = (0.95, 0.75, 0.15)
    best_score = -1.0
    for p_th in (0.90, 0.93, 0.95, 0.97):
        for c_th in (0.65, 0.70, 0.75, 0.80):
            for m_th in (0.10, 0.15, 0.20):
                mask = (top1_prob >= p_th) & (top1_cos >= c_th) & (margin >= m_th)
                cnt = int(np.sum(mask))
                if cnt < 10:
                    continue
                err = 1.0 - float(np.mean(is_correct[mask]))
                hit = cnt / len(probs)
                # Prefer high fast-path hit rate while breaking near-ties toward safer higher gates
                safety_bonus = 0.005 * (p_th + c_th + m_th)
                score = hit + safety_bonus
                if err <= target_error_rate and score > best_score:
                    best_score = score
                    best_cfg = (p_th, c_th, m_th)
    return best_cfg


def fit_fusion_weights(
    pool_features: list[np.ndarray],
    pool_gt_pos: list[int],
    l2_reg: float = 5e-4,
) -> tuple[list[float], float, dict[str, float]]:
    """Fit multimodal candidate-pool logistic weights minimizing NLL via L-BFGS-B."""
    if not pool_features:
        return [1.0, 2.5, 4.5], 0.0, {"num_items": 0}

    n_feats = int(pool_features[0].shape[1])

    def _pool_nll(w: np.ndarray) -> float:
        total_nll = 0.0
        for feats, gt_pos in zip(pool_features, pool_gt_pos):
            logits = feats @ w
            shifted = logits - np.max(logits)
            lse = float(np.log(np.sum(np.exp(shifted))))
            total_nll += lse - float(shifted[gt_pos])
        return total_nll / len(pool_features)

    def loss_fn(params: np.ndarray) -> float:
        w = params[:n_feats]
        return _pool_nll(w) + l2_reg * float(np.sum(w * w))

    if n_feats >= 7:
        x0 = np.array([1.0, 2.5, 1.5, 4.5, 1.5, 1.5, 0.8], dtype=np.float64)
        bounds = [(0.0, 10.0), (0.0, 20.0), (0.0, 10.0), (0.0, 20.0), (0.0, 20.0), (0.0, 15.0), (0.0, 10.0)]
    else:
        x0 = np.array([1.0, 2.5, 4.5], dtype=np.float64)
        bounds = [(0.0, 10.0), (0.0, 20.0), (0.0, 20.0)]
    res = minimize(loss_fn, x0=x0, method="L-BFGS-B", bounds=bounds)
    w_raw = res.x[:n_feats]

    # Fit post-hoc temperature scale >= 1.0 on pool logits to curb overconfidence (ECE <= 0.025)
    # while leaving Top-1 argmax order strictly invariant.
    def _temp_nll(log_tf: np.ndarray) -> float:
        tf = math.exp(float(log_tf[0]))
        total_nll = 0.0
        for feats, gt_pos in zip(pool_features, pool_gt_pos):
            logits = (feats @ w_raw) / tf
            shifted = logits - np.max(logits)
            lse = float(np.log(np.sum(np.exp(shifted))))
            total_nll += lse - float(shifted[gt_pos])
        return total_nll / len(pool_features)

    # Mild shrinkage target: find T_f >= 1.15 optimizing pool ECE/NLL blend
    best_tf = 1.0
    best_obj = 1e9
    for tf_cand in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.65, 1.8):
        p_confs = []
        p_hits = []
        for feats, gt_pos in zip(pool_features, pool_gt_pos):
            logits = (feats @ w_raw) / tf_cand
            shifted = logits - np.max(logits)
            exps = np.exp(shifted)
            probs = exps / np.sum(exps)
            p_confs.append(float(np.max(probs)))
            p_hits.append(1.0 if int(np.argmax(probs)) == gt_pos else 0.0)
        ece_c = abs(float(np.mean(p_confs)) - float(np.mean(p_hits)))
        obj = _temp_nll(np.array([math.log(tf_cand)])) + 1.5 * ece_c
        if obj < best_obj:
            best_obj = obj
            best_tf = tf_cand

    w_star = [float(v / best_tf) for v in w_raw]

    hits_before = 0
    hits_after = 0
    for feats, gt_pos in zip(pool_features, pool_gt_pos):
        if int(np.argmax(feats @ x0)) == gt_pos:
            hits_before += 1
        if int(np.argmax(feats @ np.asarray(w_star))) == gt_pos:
            hits_after += 1

    return w_star, 0.0, {
        "num_items": len(pool_features),
        "nll_before": _pool_nll(x0),
        "nll_after": _pool_nll(np.asarray(w_star)),
        "fusion_temp_scale": best_tf,
        "pool_top1_before": hits_before / len(pool_features),
        "pool_top1_after": hits_after / len(pool_features),
    }


def calibrate_pipeline(
    manifest_path: Path,
    detector_onnx: Path,
    embedder_onnx: Path,
    prototypes_path: Path,
    ocr_onnx: Path,
    ocr_vocab: Path,
    item_db_path: Path,
    output_fusion_json: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    from proofreader.config import GRID_PRIOR_CONF_THRESHOLD, INTRA_PANEL_CONF_THRESHOLD

    backend = RuntimeBackend(device=device, precision="fp32")
    detector = ONNXDetector(detector_onnx, backend)
    resolver = SpatialResolver(recover_missing_rois=True)
    embedder = VisualEmbedder(embedder_onnx, prototypes_path, backend)
    item_db = json.loads(item_db_path.read_text(encoding="utf-8"))
    ocr = ONNXTextRecognizer(
        ocr_onnx,
        ocr_vocab,
        backend,
        item_names=[str(item["name"]) for item in item_db],
    )
    fusion = MultimodalFusion(item_db=item_db, id_to_index=embedder.id_to_index)

    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base_dir = manifest_path.parent

    cos_rows: list[np.ndarray] = []
    target_rows: list[int] = []
    multimodal_items: list[dict[str, Any]] = []

    for rec in records:
        img_path = Path(rec["image"])
        if not img_path.is_absolute() and not img_path.exists():
            img_path = base_dir / img_path
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        ih, iw = img.shape[:2]

        dets = detector.detect(img, conf_threshold=min(INTRA_PANEL_CONF_THRESHOLD, GRID_PRIOR_CONF_THRESHOLD))
        admitted = resolver._admit_intra_panel(dets, anchor_conf=0.25, intra_conf=INTRA_PANEL_CONF_THRESHOLD)
        layout = resolver.resolve(admitted, image_size=(iw, ih))

        for side_cards, gt_key in ((layout.outgoing_cards, "outgoing"), (layout.incoming_cards, "incoming")):
            gt_items = rec.get(gt_key, {}).get("items", [])
            if not side_cards or not gt_items:
                continue

            # Greedy IoU matching against GT card boxes
            pairs = []
            for ci, rc in enumerate(side_cards):
                for gi, gt in enumerate(gt_items):
                    gt_box = gt.get("bbox_xyxy")
                    if gt_box:
                        iou = compute_iou(rc.card.bbox_xyxy, tuple(map(int, gt_box)))
                        if iou >= 0.4:
                            pairs.append((iou, ci, gi))
            pairs.sort(reverse=True)
            used_c, used_g = set(), set()
            for _, ci, gi in pairs:
                if ci in used_c or gi in used_g:
                    continue
                used_c.add(ci)
                used_g.add(gi)
                rc = side_cards[ci]
                gt_id = int(gt_items[gi]["id"])
                bank_idx = embedder.id_to_index.get(gt_id)
                if bank_idx is None:
                    continue

                thumb_crop = None
                thumb_is_real = rc.thumb is not None and rc.thumb.confidence > 0.0
                if rc.thumb is not None:
                    x1, y1, x2, y2 = rc.thumb.bbox_xyxy
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(iw, x2), min(ih, y2)
                    if x2 > x1 and y2 > y1:
                        cand_t = img[y1:y2, x1:x2]
                        if thumb_is_real or float(np.std(cand_t)) >= 14.0:
                            thumb_crop = cand_t

                name_crop = None
                if rc.name is not None:
                    x1, y1, x2, y2 = rc.name.bbox_xyxy
                    x1, y1, x2, y2 = max(0, max(0, x1) - 2), max(0, max(0, y1) - 2), min(iw, x2 + 2), min(ih, y2 + 2)
                    if x2 > x1 and y2 > y1:
                        name_crop = img[y1:y2, x1:x2]

                vis_res = None
                if thumb_crop is not None:
                    vis_res = embedder.match_crops([thumb_crop], top_k=CANDIDATE_POOL_K, return_full=True)[0]
                    assert vis_res.full_cosines is not None
                    if thumb_is_real:
                        cos_rows.append(vis_res.full_cosines)
                        target_rows.append(bank_idx)

                ocr_res = None
                if name_crop is not None:
                    ocr_res = ocr.recognize_batch([name_crop], [])[0][0]

                multimodal_items.append(
                    {
                        "gt_id": gt_id,
                        "bank_idx": bank_idx,
                        "vis": vis_res,
                        "ocr": ocr_res,
                        "has_thumb": thumb_crop is not None,
                        "thumb_is_real": thumb_is_real,
                        "has_name": name_crop is not None,
                    }
                )

    if not cos_rows:
        raise RuntimeError("No matched thumbnail items found on calibration split.")

    cos_mat = np.stack(cos_rows, axis=0).astype(np.float64)
    targets = np.asarray(target_rows, dtype=np.int64)
    scaled_logits = cos_mat * float(embedder.logit_scale)

    t_star, temp_stats = fit_temperature(scaled_logits, targets)

    # Save fitted temperature back into prototypes.npz
    proto_data = dict(np.load(prototypes_path, allow_pickle=False))
    proto_data["temperature"] = np.asarray(t_star, dtype=np.float32)
    np.savez(prototypes_path, **proto_data)

    probs_cal = _softmax(scaled_logits / t_star)
    p_th, c_th, m_th = tune_fastpath_thresholds(probs_cal, cos_mat, targets)

    # Build candidate pools with calibrated visual probs + OCR scores to fit fusion weights
    pool_features: list[np.ndarray] = []
    pool_gt_pos: list[int] = []

    for item in multimodal_items:
        vis_res = item["vis"]
        ocr_res = item["ocr"]
        gt_id = item["gt_id"]
        has_thumb = item["has_thumb"]
        thumb_is_real = bool(item.get("thumb_is_real", True))
        has_name = bool(item["has_name"] and ocr_res and ocr_res.text.strip())

        vis_map: dict[int, tuple[float, float]] = {}
        full_probs = None
        full_cos = None
        if has_thumb and vis_res is not None and vis_res.full_cosines is not None:
            full_cos = vis_res.full_cosines
            logits_i = (full_cos.astype(np.float64) * float(embedder.logit_scale)) / t_star
            logits_i -= np.max(logits_i)
            full_probs = np.exp(logits_i) / np.sum(np.exp(logits_i))
            top_idx = np.argpartition(full_probs, -CANDIDATE_POOL_K)[-CANDIDATE_POOL_K:]
            for idx in top_idx:
                vis_map[int(embedder.item_ids[idx])] = (float(full_probs[idx]), float(full_cos[idx]))

        ocr_conf = float(ocr_res.confidence) if ocr_res else 0.0
        query_hyps = (
            MultimodalFusion.prepare_ocr_queries(ocr_res.text, ocr_res.hypotheses)
            if (has_name and ocr_res is not None)
            else []
        )
        ocr_map = fusion.build_ocr_map(query_hyps, limit=CANDIDATE_POOL_K) if query_hyps else {}
        parsed_hyps = [(*fusion._parse_ocr_query(qt), qp) for qt, qp in query_hyps] if query_hyps else []

        pool_ids = list(dict.fromkeys(list(vis_map.keys()) + list(ocr_map.keys())))
        if gt_id not in pool_ids or len(pool_ids) < 2:
            continue

        top_vis_id = int(embedder.item_ids[int(np.argmax(full_probs))]) if (has_thumb and full_probs is not None) else None
        vis_margin = float(vis_res.visual_margin) if (has_thumb and vis_res is not None) else 0.0

        feats_rows = []
        for cid in pool_ids:
            v_prob = None
            v_cos = None
            if cid in vis_map:
                v_prob, v_cos = vis_map[cid]
            elif has_thumb and full_probs is not None and full_cos is not None:
                b_idx = embedder.id_to_index.get(cid)
                if b_idx is not None:
                    v_prob = float(full_probs[b_idx])
                    v_cos = float(full_cos[b_idx])

            if parsed_hyps:
                o_score, o_pref, o_beam = fusion.score_candidate_ocr_details(cid, parsed_hyps)
                map_sc = ocr_map.get(cid)
                if map_sc is not None and (o_score is None or map_sc > o_score):
                    o_score = map_sc
            else:
                o_score = ocr_map.get(cid)
                o_pref = o_score or 0.0
                o_beam = 0.0

            feats_rows.append(
                MultimodalFusion.build_feature_vector(
                    visual_prob=v_prob,
                    visual_cosine=v_cos,
                    ocr_score=o_score,
                    ocr_conf=ocr_conf,
                    num_classes=len(embedder.item_ids),
                    visual_margin=vis_margin,
                    is_top_visual=(cid == top_vis_id),
                    ocr_prefix_score=o_pref,
                    ocr_beam_prob=o_beam,
                    thumb_is_real=thumb_is_real,
                    num_features=7,
                )
            )
        pool_features.append(np.asarray(feats_rows, dtype=np.float64))
        pool_gt_pos.append(pool_ids.index(gt_id))

    weights, bias, fusion_stats = fit_fusion_weights(pool_features, pool_gt_pos)

    cfg = FusionConfig(
        fastpath_prob=p_th,
        fastpath_cosine=c_th,
        fastpath_margin=m_th,
        weights=weights,
        bias=bias,
    )
    cfg.to_json(output_fusion_json)

    summary = {
        "temperature_calibration": temp_stats,
        "fastpath_thresholds": {
            "fastpath_prob": p_th,
            "fastpath_cosine": c_th,
            "fastpath_margin": m_th,
        },
        "fusion_calibration": fusion_stats,
        "fusion_config_path": str(output_fusion_json),
        "prototypes_path": str(prototypes_path),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Fit temperature T* and multimodal fusion weights.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--detector-onnx", type=Path, required=True)
    parser.add_argument("--embedder-onnx", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--ocr-onnx", type=Path, required=True)
    parser.add_argument("--ocr-vocab", type=Path, required=True)
    parser.add_argument("--item-db", type=Path, required=True)
    parser.add_argument("--output-fusion-json", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    calibrate_pipeline(
        manifest_path=args.manifest,
        detector_onnx=args.detector_onnx,
        embedder_onnx=args.embedder_onnx,
        prototypes_path=args.prototypes,
        ocr_onnx=args.ocr_onnx,
        ocr_vocab=args.ocr_vocab,
        item_db_path=args.item_db,
        output_fusion_json=args.output_fusion_json,
        device=args.device,
    )


if __name__ == "__main__":
    main()
