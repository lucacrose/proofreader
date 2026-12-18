"""Reproducible evaluation harness for Proofreader v1.x and v2.0.

Computes detection (COCO mAP@50, mAP@50:95), classification (Top-1/3/5, MRR),
calibration (ECE, Brier, AUROC, Risk-Coverage), OCR (CER, WER, Robux exact match),
and end-to-end metrics (Trade Exact Match, Item-Set F1, Fast-Path Rate, stage latencies).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Callable, Iterable, Optional

import cv2
import numpy as np

# Allow running directly from repository root without editable install
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from proofreader.config import CLASS_NAMES
from proofreader.pipeline.resolver import compute_iou
from proofreader.schema import Detection, ItemPrediction, TradePrediction


def levenshtein_distance(seq_a: Iterable[Any], seq_b: Iterable[Any]) -> int:
    a = list(seq_a)
    b = list(seq_b)
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(predictions: list[str], references: list[str]) -> float:
    total_edits = 0
    total_chars = 0
    for pred, ref in zip(predictions, references):
        total_edits += levenshtein_distance(pred, ref)
        total_chars += len(ref)
    return float(total_edits / total_chars) if total_chars > 0 else 0.0


def compute_wer(predictions: list[str], references: list[str]) -> float:
    total_edits = 0
    total_words = 0
    for pred, ref in zip(predictions, references):
        ref_words = ref.split()
        pred_words = pred.split()
        total_edits += levenshtein_distance(pred_words, ref_words)
        total_words += len(ref_words)
    return float(total_edits / total_words) if total_words > 0 else 0.0


def compute_ece(confidences: list[float], correct: list[int], n_bins: int = 15) -> float:
    if not confidences:
        return 0.0
    conf_arr = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    corr_arr = np.asarray(correct, dtype=np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf_arr)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (conf_arr >= lo) & (conf_arr <= hi)
        else:
            mask = (conf_arr > lo) & (conf_arr <= hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc_bin = float(np.mean(corr_arr[mask]))
        conf_bin = float(np.mean(conf_arr[mask]))
        ece += (count / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_brier(confidences: list[float], correct: list[int]) -> float:
    if not confidences:
        return 0.0
    conf_arr = np.asarray(confidences, dtype=np.float64)
    corr_arr = np.asarray(correct, dtype=np.float64)
    return float(np.mean((conf_arr - corr_arr) ** 2))


def compute_auroc(scores: list[float], labels: list[int]) -> Optional[float]:
    if not scores or len(scores) != len(labels):
        return None
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[y == 1]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_risk_coverage(
    confidences: list[float],
    correct: list[int],
    coverages: tuple[float, ...] = (0.90, 0.95, 0.99, 1.00),
) -> list[dict[str, float]]:
    if not confidences:
        return []
    paired = sorted(zip(confidences, correct), key=lambda x: x[0], reverse=True)
    n = len(paired)
    table = []
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        subset = paired[:k]
        acc = sum(y for _, y in subset) / k
        threshold = subset[-1][0]
        table.append(
            {
                "target_coverage": float(cov),
                "actual_coverage": k / n,
                "count": k,
                "threshold": float(threshold),
                "accuracy": float(acc),
                "risk": float(1.0 - acc),
            }
        )
    return table


def _average_precision_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0 + 1e-6]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    recall_points = np.linspace(0.0, 1.0, 101)
    indices = np.searchsorted(recalls, recall_points, side="left")
    interp_prec = np.where(indices < len(recalls), mpre[indices + 1], 0.0)
    return float(np.mean(interp_prec))


def compute_coco_map(
    pred_boxes_per_img: list[list[Detection]],
    gt_boxes_per_img: list[list[dict[str, Any]]],
    iou_thresholds: Optional[list[float]] = None,
) -> dict[str, Any]:
    if iou_thresholds is None:
        iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]

    gt_classes = sorted(
        {int(gt["class_id"]) for gts in gt_boxes_per_img for gt in gts}
    )
    if not gt_classes:
        return {"mAP50": 0.0, "mAP50_95": 0.0, "per_class_ap50": {}}

    aps_by_thresh: dict[float, list[float]] = {t: [] for t in iou_thresholds}
    per_class_ap50: dict[str, float] = {}
    per_class_prf50: dict[str, dict[str, float]] = {}

    for cls_id in gt_classes:
        cls_preds = []
        cls_gts_by_img: dict[int, list[tuple[int, int, int, int]]] = {}
        total_gts = 0
        for img_idx, (preds, gts) in enumerate(zip(pred_boxes_per_img, gt_boxes_per_img)):
            gt_list = [tuple(map(int, gt["bbox_xyxy"])) for gt in gts if int(gt["class_id"]) == cls_id]
            cls_gts_by_img[img_idx] = gt_list
            total_gts += len(gt_list)
            for p in preds:
                if p.class_id == cls_id:
                    cls_preds.append((p.confidence, img_idx, p.bbox_xyxy))

        cls_preds.sort(key=lambda x: x[0], reverse=True)
        cls_name = CLASS_NAMES.get(cls_id, str(cls_id))

        for thresh in iou_thresholds:
            matched = {img_idx: [False] * len(boxes) for img_idx, boxes in cls_gts_by_img.items()}
            tp = np.zeros(len(cls_preds), dtype=np.float64)
            fp = np.zeros(len(cls_preds), dtype=np.float64)

            for p_idx, (_, img_idx, p_box) in enumerate(cls_preds):
                gt_boxes = cls_gts_by_img[img_idx]
                best_iou = 0.0
                best_gt_idx = -1
                for g_idx, g_box in enumerate(gt_boxes):
                    iou = compute_iou(p_box, g_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = g_idx
                if best_iou >= thresh and best_gt_idx >= 0 and not matched[img_idx][best_gt_idx]:
                    matched[img_idx][best_gt_idx] = True
                    tp[p_idx] = 1.0
                else:
                    fp[p_idx] = 1.0

            if total_gts == 0 or len(cls_preds) == 0:
                ap = 0.0
                prec_val = 0.0
                rec_val = 0.0
            else:
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                recalls = tp_cum / total_gts
                precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
                ap = _average_precision_101(recalls, precisions)
                prec_val = float(tp_cum[-1] / (tp_cum[-1] + fp_cum[-1]))
                rec_val = float(tp_cum[-1] / total_gts)

            aps_by_thresh[thresh].append(ap)
            if abs(thresh - 0.50) < 1e-6:
                per_class_ap50[cls_name] = ap
                f1 = (2 * prec_val * rec_val / (prec_val + rec_val)) if (prec_val + rec_val) > 0 else 0.0
                per_class_prf50[cls_name] = {
                    "precision": prec_val,
                    "recall": rec_val,
                    "f1": f1,
                    "ap50": ap,
                }

    map50 = float(np.mean(aps_by_thresh[0.50])) if aps_by_thresh[0.50] else 0.0
    all_thresh_means = [float(np.mean(aps_by_thresh[t])) for t in iou_thresholds if aps_by_thresh[t]]
    map50_95 = float(np.mean(all_thresh_means)) if all_thresh_means else 0.0
    return {
        "mAP50": map50,
        "mAP50_95": map50_95,
        "per_class_ap50": per_class_ap50,
        "per_class_at_50": per_class_prf50,
    }


def _load_yolo_gt_boxes(label_path: Path, width: int, height: int) -> list[dict[str, Any]]:
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        x1 = int(round((cx - w / 2.0) * width))
        y1 = int(round((cy - h / 2.0) * height))
        x2 = int(round((cx + w / 2.0) * width))
        y2 = int(round((cy + h / 2.0) * height))
        boxes.append({"class_id": cls_id, "bbox_xyxy": [x1, y1, x2, y2]})
    return boxes


def _match_side_items(
    pred_items: list[ItemPrediction], gt_items: list[dict[str, Any]]
) -> list[tuple[Optional[ItemPrediction], dict[str, Any]]]:
    has_boxes = any("bbox_xyxy" in gt for gt in gt_items)
    if has_boxes and pred_items:
        pairs: list[tuple[float, int, int]] = []
        for p_idx, pred in enumerate(pred_items):
            for g_idx, gt in enumerate(gt_items):
                gt_box = gt.get("bbox_xyxy")
                if not gt_box:
                    continue
                iou = compute_iou(pred.card_bbox, tuple(map(int, gt_box)))
                if iou >= 0.3:
                    pairs.append((iou, p_idx, g_idx))
        pairs.sort(reverse=True)
        used_p: set[int] = set()
        used_g: set[int] = set()
        matched: dict[int, ItemPrediction] = {}
        for _, p_idx, g_idx in pairs:
            if p_idx in used_p or g_idx in used_g:
                continue
            used_p.add(p_idx)
            used_g.add(g_idx)
            matched[g_idx] = pred_items[p_idx]
        return [(matched.get(g_idx), gt) for g_idx, gt in enumerate(gt_items)]

    return [
        (pred_items[i] if i < len(pred_items) else None, gt)
        for i, gt in enumerate(gt_items)
    ]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def evaluate_predictions(
    records: list[dict[str, Any]],
    predictions: list[TradePrediction],
) -> dict[str, Any]:
    pred_boxes_all: list[list[Detection]] = []
    gt_boxes_all: list[list[dict[str, Any]]] = []

    top1_hits: list[int] = []
    top3_hits: list[int] = []
    top5_hits: list[int] = []
    rr_list: list[float] = []
    matched_confidences: list[float] = []
    matched_correct: list[int] = []
    missed_detections = 0

    ocr_preds: list[str] = []
    ocr_refs: list[str] = []

    robux_exact_hits: list[int] = []
    robux_preds_str: list[str] = []
    robux_refs_str: list[str] = []

    trade_exact_hits: list[int] = []
    total_pred_items = 0
    total_gt_items = 0
    total_matched_set_items = 0

    fastpath_count = 0
    total_items_predicted = 0

    stage_latencies: dict[str, list[float]] = {
        "preprocess_ms": [],
        "detect_ms": [],
        "resolve_ms": [],
        "embed_ms": [],
        "ocr_ms": [],
        "fusion_ms": [],
        "total_ms": [],
    }

    for rec, pred in zip(records, predictions):
        pred_boxes_all.append(pred.detections)
        gt_boxes_all.append(rec.get("detections", []))

        for field_name in stage_latencies:
            stage_latencies[field_name].append(float(getattr(pred.latency, field_name)))

        pred_out_ids = [it.id for it in pred.outgoing.items]
        pred_in_ids = [it.id for it in pred.incoming.items]
        gt_out = rec.get("outgoing", {})
        gt_in = rec.get("incoming", {})
        gt_out_items = gt_out.get("items", [])
        gt_in_items = gt_in.get("items", [])
        gt_out_ids = [int(it["id"]) for it in gt_out_items]
        gt_in_ids = [int(it["id"]) for it in gt_in_items]
        gt_out_robux = int(gt_out.get("robux_value", 0))
        gt_in_robux = int(gt_in.get("robux_value", 0))

        # Trade Exact Match
        if "outgoing" in rec or "incoming" in rec:
            exact = (
                pred_out_ids == gt_out_ids
                and pred_in_ids == gt_in_ids
                and pred.outgoing.robux_value == gt_out_robux
                and pred.incoming.robux_value == gt_in_robux
            )
            trade_exact_hits.append(1 if exact else 0)

            pred_counter = Counter([("out", i) for i in pred_out_ids] + [("in", i) for i in pred_in_ids])
            gt_counter = Counter([("out", i) for i in gt_out_ids] + [("in", i) for i in gt_in_ids])
            total_pred_items += sum(pred_counter.values())
            total_gt_items += sum(gt_counter.values())
            total_matched_set_items += sum((pred_counter & gt_counter).values())

            robux_exact_hits.append(1 if pred.outgoing.robux_value == gt_out_robux else 0)
            robux_exact_hits.append(1 if pred.incoming.robux_value == gt_in_robux else 0)
            robux_preds_str.extend([str(pred.outgoing.robux_value), str(pred.incoming.robux_value)])
            robux_refs_str.extend([str(gt_out_robux), str(gt_in_robux)])

        for side_pred, gt_items in ((pred.outgoing, gt_out_items), (pred.incoming, gt_in_items)):
            for it in side_pred.items:
                total_items_predicted += 1
                if it.decision_source == "visual_fastpath":
                    fastpath_count += 1

            for matched_pred, gt_item in _match_side_items(side_pred.items, gt_items):
                gt_id = int(gt_item["id"])
                gt_name = str(gt_item.get("name", ""))
                if matched_pred is None:
                    missed_detections += 1
                    top1_hits.append(0)
                    top3_hits.append(0)
                    top5_hits.append(0)
                    rr_list.append(0.0)
                    continue

                cand_ids = [c.id for c in matched_pred.top_k]
                is_top1 = int(len(cand_ids) > 0 and cand_ids[0] == gt_id)
                top1_hits.append(is_top1)
                top3_hits.append(int(gt_id in cand_ids[:3]))
                top5_hits.append(int(gt_id in cand_ids[:5]))

                if gt_id in cand_ids:
                    rr_list.append(1.0 / (cand_ids.index(gt_id) + 1))
                else:
                    rr_list.append(0.0)

                matched_confidences.append(float(matched_pred.confidence))
                matched_correct.append(is_top1)

                if matched_pred.ocr_triggered and matched_pred.ocr_raw_text is not None and gt_name:
                    ocr_preds.append(matched_pred.ocr_raw_text.lower().strip())
                    ocr_refs.append(gt_name.lower().strip())

    has_det_gt = any(bool(g) for g in gt_boxes_all)
    det_metrics = compute_coco_map(pred_boxes_all, gt_boxes_all) if has_det_gt else {}

    item_prec = (total_matched_set_items / total_pred_items) if total_pred_items > 0 else 0.0
    item_rec = (total_matched_set_items / total_gt_items) if total_gt_items > 0 else 0.0
    item_set_f1 = (
        2 * item_prec * item_rec / (item_prec + item_rec)
        if (item_prec + item_rec) > 0
        else 0.0
    )

    latency_summary = {
        k: {
            "p50": round(_percentile(vals, 50), 3),
            "p95": round(_percentile(vals, 95), 3),
            "p99": round(_percentile(vals, 99), 3),
            "mean": round(statistics.mean(vals), 3) if vals else 0.0,
        }
        for k, vals in stage_latencies.items()
    }

    return {
        "num_images": len(records),
        "detection": det_metrics,
        "classification": {
            "num_items": len(top1_hits),
            "num_matched_items": len(matched_confidences),
            "missed_detections": missed_detections,
            "top1_accuracy": float(np.mean(top1_hits)) if top1_hits else 0.0,
            "top1_matched_accuracy": float(np.mean(matched_correct)) if matched_correct else 0.0,
            "top3_accuracy": float(np.mean(top3_hits)) if top3_hits else 0.0,
            "top5_accuracy": float(np.mean(top5_hits)) if top5_hits else 0.0,
            "mrr": float(np.mean(rr_list)) if rr_list else 0.0,
        },
        "calibration": {
            "num_samples": len(matched_confidences),
            "ece_15": compute_ece(matched_confidences, matched_correct, n_bins=15),
            "brier_score": compute_brier(matched_confidences, matched_correct),
            "auroc": compute_auroc(matched_confidences, matched_correct),
            "risk_coverage": compute_risk_coverage(matched_confidences, matched_correct),
        },
        "ocr": {
            "num_ocr_items": len(ocr_preds),
            "item_cer": compute_cer(ocr_preds, ocr_refs),
            "item_wer": compute_wer(ocr_preds, ocr_refs),
            "robux_exact_accuracy": float(np.mean(robux_exact_hits)) if robux_exact_hits else 0.0,
            "robux_cer": compute_cer(robux_preds_str, robux_refs_str),
        },
        "end_to_end": {
            "trade_exact_match": float(np.mean(trade_exact_hits)) if trade_exact_hits else 0.0,
            "item_set_f1": float(item_set_f1),
            "fastpath_hit_rate": (fastpath_count / total_items_predicted) if total_items_predicted > 0 else 0.0,
        },
        "latency_ms": latency_summary,
    }


def load_dataset_records(
    manifest_path: Optional[Path] = None,
    yolo_val_dir: Optional[Path] = None,
    max_samples: Optional[int] = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if manifest_path is not None:
        base_dir = manifest_path.parent
        if manifest_path.suffix == ".jsonl":
            raw_items = [
                json.loads(line)
                for line in manifest_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            raw_items = json.loads(manifest_path.read_text(encoding="utf-8"))

        for rec in raw_items:
            img_path = Path(rec["image"])
            if not img_path.is_absolute() and not img_path.exists():
                img_path = base_dir / img_path
            rec = dict(rec)
            rec["image"] = str(img_path)
            if "detections" not in rec and "yolo_label" in rec:
                img = cv2.imread(str(img_path))
                if img is not None:
                    h, w = img.shape[:2]
                    lbl_path = Path(rec["yolo_label"])
                    if not lbl_path.is_absolute() and not lbl_path.exists():
                        lbl_path = base_dir / lbl_path
                    rec["detections"] = _load_yolo_gt_boxes(lbl_path, w, h)
            records.append(rec)
    elif yolo_val_dir is not None:
        img_dir = yolo_val_dir / "images"
        lbl_dir = yolo_val_dir / "labels"
        for img_path in sorted(img_dir.glob("*.*")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            records.append(
                {
                    "image": str(img_path),
                    "detections": _load_yolo_gt_boxes(lbl_path, w, h),
                }
            )
            if max_samples and len(records) >= max_samples:
                break

    if max_samples is not None:
        records = records[:max_samples]
    return records


def run_evaluation(
    records: list[dict[str, Any]],
    engine_factory: Callable[[], Any],
    conf_threshold: float = 0.25,
    top_k: int = 5,
    warmup: int = 3,
) -> dict[str, Any]:
    engine = engine_factory()
    if not records:
        raise ValueError("No evaluation records provided.")

    for idx in range(min(warmup, len(records))):
        engine.analyze(records[idx]["image"], conf_threshold=conf_threshold, top_k=top_k)

    predictions: list[TradePrediction] = []
    for rec in records:
        pred = engine.analyze(rec["image"], conf_threshold=conf_threshold, top_k=top_k)
        predictions.append(pred)

    report = evaluate_predictions(records, predictions)
    report["provider"] = predictions[0].provider if predictions else "unknown"
    report["model_version"] = predictions[0].model_version if predictions else "unknown"
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate Proofreader detection, classification, calibration, and latency.")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to JSON/JSONL ground-truth manifest.")
    parser.add_argument("--yolo-val-dir", type=Path, default=None, help="Path to YOLO val directory (with images/ and labels/).")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap number of samples evaluated.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K item candidates to output.")
    parser.add_argument("--devices", nargs="+", default=["auto"], help="Device/provider overrides to evaluate.")
    parser.add_argument("--precision", type=str, default="auto", help="Model precision override (auto, fp16, int8, fp32).")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional output path for JSON metrics report.")
    args = parser.parse_args()

    from proofreader import TradeEngine

    records = load_dataset_records(
        manifest_path=args.manifest,
        yolo_val_dir=args.yolo_val_dir,
        max_samples=args.max_samples,
    )
    if not records:
        raise SystemExit("No evaluation records found. Provide --manifest or --yolo-val-dir.")

    reports = {}
    for dev in args.devices:
        report = run_evaluation(
            records=records,
            engine_factory=lambda d=dev: TradeEngine(device=d, precision=args.precision, top_k=args.top_k),
            conf_threshold=args.conf,
            top_k=args.top_k,
        )
        reports[dev] = report
        print(json.dumps({dev: report}, indent=2))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
