"""Automated failure-slice audit for Proofreader v2 on eval_test / eval_cal.

Dumps OCR-rescue Rank-2/3 misses, OCR-rescue out-of-Top-3 misses, Robux misses,
and missed card detections with exact 7-feature comparisons and crop diagnostics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Optional

import cv2
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from evaluate import _match_side_items, load_dataset_records
from proofreader.engine import TradeEngine, load_image
from proofreader.pipeline.ocr import _maybe_stretch_contrast, _split_multiline_crop
from proofreader.pipeline.resolver import compute_iou
from proofreader.schema import Detection, ItemCandidate, ItemPrediction, TradePrediction


def _ioa(box_inner: tuple[int, int, int, int], box_outer: tuple[int, int, int, int]) -> float:
    x1 = max(box_inner[0], box_outer[0])
    y1 = max(box_inner[1], box_outer[1])
    x2 = min(box_inner[2], box_outer[2])
    y2 = min(box_inner[3], box_outer[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    area_in = max(1, (box_inner[2] - box_inner[0]) * (box_inner[3] - box_inner[1]))
    return float((x2 - x1) * (y2 - y1)) / float(area_in)


def _cand_features(
    eng: TradeEngine,
    pred_item: ItemPrediction,
    cand: Optional[ItemCandidate],
    visual_margin: float,
    top_vis_id: Optional[int],
    thumb_is_real: bool,
) -> Optional[list[float]]:
    if cand is None:
        return None
    ocr_raw = pred_item.ocr_raw_text or ""
    parsed_hyps = [
        (*eng.fusion._parse_ocr_query(qt), qp)
        for qt, qp in eng.fusion.prepare_ocr_queries(ocr_raw)
    ] if ocr_raw.strip() else []
    if parsed_hyps:
        o_sc, o_pref, o_beam = eng.fusion.score_candidate_ocr_details(cand.id, parsed_hyps)
        if cand.ocr_score is not None and (o_sc is None or cand.ocr_score > o_sc):
            o_sc = cand.ocr_score
    else:
        o_sc = cand.ocr_score
        o_pref = o_sc or 0.0
        o_beam = 0.0

    feats = eng.fusion.build_feature_vector(
        visual_prob=cand.visual_prob,
        visual_cosine=cand.visual_cosine,
        ocr_score=o_sc,
        ocr_conf=float(pred_item.ocr_confidence or 0.0),
        num_classes=eng.fusion.num_classes,
        visual_margin=visual_margin,
        is_top_visual=(cand.id == top_vis_id),
        ocr_prefix_score=o_pref,
        ocr_beam_prob=o_beam,
        thumb_is_real=thumb_is_real,
        num_features=7,
    )
    return [round(float(x), 4) for x in feats]


def _save_name_crop_panel(
    crop_bgr: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    strips = _split_multiline_crop(crop_bgr)
    stretched = _maybe_stretch_contrast(crop_bgr)
    panels = [crop_bgr, stretched] + strips
    max_w = max(p.shape[1] for p in panels)
    padded: list[np.ndarray] = []
    for p in panels:
        if p.shape[1] < max_w:
            p = cv2.copyMakeBorder(p, 0, 0, 0, max_w - p.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40))
        padded.append(p)
        padded.append(np.full((2, max_w, 3), 200, dtype=np.uint8))
    cv2.imwrite(str(out_path), np.vstack(padded[:-1]))


def run_audit(
    manifest_path: Path,
    *,
    device: str = "tensorrt",
    bundle_dir: Optional[Path] = None,
    output_dir: Path = Path("error_audit_out"),
    save_crops: bool = True,
) -> dict[str, Any]:
    records = load_dataset_records(manifest_path=manifest_path)
    eng = TradeEngine(device=device, bundle_dir=bundle_dir, top_k=5, warmup=True)

    id_to_name = eng.fusion.id_to_name
    ocr_rank23: list[dict[str, Any]] = []
    ocr_out_top3: list[dict[str, Any]] = []
    robux_misses: list[dict[str, Any]] = []
    missed_detections: list[dict[str, Any]] = []

    crops_dir = output_dir / "crops"
    img_cache: dict[str, np.ndarray] = {}

    def get_img(path_str: str) -> np.ndarray:
        if path_str not in img_cache:
            img_cache[path_str] = load_image(path_str)
        return img_cache[path_str]

    for rec_idx, rec in enumerate(records):
        img_path = rec["image"]
        img_name = Path(img_path).name
        pred: TradePrediction = eng.analyze(img_path, top_k=5)

        img_np = get_img(img_path)
        ih, iw = img_np.shape[:2]

        # Audit items per side
        for side_name, side_pred in (("outgoing", pred.outgoing), ("incoming", pred.incoming)):
            gt_side = rec.get(side_name, {})
            gt_items = gt_side.get("items", [])
            gt_robux = int(gt_side.get("robux_value", 0))

            # Check Robux misses
            if side_pred.robux_value != gt_robux:
                rb = side_pred.robux
                vb = rb.value_bbox if rb else None
                lb = rb.line_bbox if rb else None
                rb_entry: dict[str, Any] = {
                    "img_idx": rec_idx,
                    "image": img_name,
                    "side": side_name,
                    "gt_robux": gt_robux,
                    "pred_robux": side_pred.robux_value,
                    "raw_text": rb.raw_text if rb else None,
                    "confidence": round(float(rb.confidence), 4) if rb else None,
                    "char_confidences": [round(float(c), 4) for c in rb.char_confidences] if rb else [],
                    "value_bbox": list(vb) if vb else None,
                    "line_bbox": list(lb) if lb else None,
                    "value_wh": [vb[2] - vb[0], vb[3] - vb[1]] if vb else None,
                    "line_wh": [lb[2] - lb[0], lb[3] - lb[1]] if lb else None,
                    "top_k": rb.top_k if rb else [],
                    "det_confidence": round(float(rb.det_confidence), 4) if rb else None,
                }
                if save_crops and rb is not None and vb is not None:
                    crop = img_np[max(0, vb[1] - 4) : min(ih, vb[3] + 4), max(0, vb[0] - 8) : min(iw, vb[2] + 8)]
                    if crop.size > 0:
                        out_p = crops_dir / "robux" / f"{rec_idx:03d}_{img_name}_{side_name}.png"
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(out_p), _maybe_stretch_contrast(crop))
                        rb_entry["crop_file"] = str(out_p)
                robux_misses.append(rb_entry)

            matched_pairs = _match_side_items(side_pred.items, gt_items)
            for mp, gt in matched_pairs:
                gt_id = int(gt["id"])
                gt_name = id_to_name.get(gt_id, str(gt.get("name", gt_id)))
                thumb_hidden = bool(gt.get("thumb_hidden", False))
                name_hidden = bool(gt.get("name_hidden", False))

                if mp is None:
                    # Missed detection — inspect low-conf raw YOLO boxes at conf=0.01
                    raw_dets = eng.detector.detect(img_np, conf_threshold=0.01)
                    gt_box = tuple(map(int, gt["bbox_xyxy"])) if "bbox_xyxy" in gt else None
                    best_raw: dict[str, Any] = {}
                    if gt_box is not None:
                        for lbl in ("item_card", "item_thumb", "item_name"):
                            matches = [
                                (d.confidence, compute_iou(d.bbox_xyxy, gt_box), _ioa(d.bbox_xyxy, gt_box), list(d.bbox_xyxy))
                                for d in raw_dets
                                if d.label == lbl and (_ioa(d.bbox_xyxy, gt_box) > 0.1 or compute_iou(d.bbox_xyxy, gt_box) > 0.1)
                            ]
                            matches.sort(reverse=True)
                            if matches:
                                conf, iou, ioa, box = matches[0]
                                best_raw[lbl] = {
                                    "conf": round(float(conf), 4),
                                    "iou": round(float(iou), 4),
                                    "ioa": round(float(ioa), 4),
                                    "bbox": box,
                                }
                    missed_detections.append(
                        {
                            "img_idx": rec_idx,
                            "image": img_name,
                            "side": side_name,
                            "image_wh": [iw, ih],
                            "gt_id": gt_id,
                            "gt_name": gt_name,
                            "gt_bbox": list(gt_box) if gt_box else None,
                            "thumb_hidden": thumb_hidden,
                            "name_hidden": name_hidden,
                            "side_detected_cards": len(side_pred.items),
                            "side_gt_cards": len(gt_items),
                            "best_raw_yolo_lt012": best_raw,
                        }
                    )
                    continue

                if mp.id == gt_id:
                    continue

                # Check OCR rescue / hidden-thumb failures
                if thumb_hidden:
                    top_ids = [c.id for c in mp.top_k]
                    rank = (top_ids.index(gt_id) + 1) if gt_id in top_ids else None
                    name_crop = (
                        img_np[
                            max(0, mp.name_bbox[1] - 2) : min(ih, mp.name_bbox[3] + 2),
                            max(0, mp.name_bbox[0] - 2) : min(iw, mp.name_bbox[2] + 2),
                        ]
                        if mp.name_bbox
                        else None
                    )
                    strips = _split_multiline_crop(name_crop) if (name_crop is not None and name_crop.size > 0) else []
                    nb = mp.name_bbox
                    nwh = [nb[2] - nb[0], nb[3] - nb[1]] if nb else None
                    raw_txt = mp.ocr_raw_text or ""
                    is_trunc = raw_txt.rstrip().endswith(("...", "..", "."))

                    # Determine whether thumb was real or synthetic blank
                    thumb_is_real = False
                    if mp.thumb_bbox is not None:
                        tc = img_np[mp.thumb_bbox[1] : mp.thumb_bbox[3], mp.thumb_bbox[0] : mp.thumb_bbox[2]]
                        thumb_is_real = tc.size > 0 and float(np.std(tc)) >= 14.0
                    vis_cands = [c for c in mp.top_k if c.visual_prob is not None]
                    top_vis_id = max(vis_cands, key=lambda c: c.visual_prob or 0.0).id if vis_cands else None
                    vis_margin = float(mp.visual_margin or 0.0)

                    # Score GT candidate directly to print 7 features alongside winner
                    gt_cand = next((c for c in mp.top_k if c.id == gt_id), None)
                    win_cand = mp.top_k[0] if mp.top_k else None

                    entry: dict[str, Any] = {
                        "img_idx": rec_idx,
                        "image": img_name,
                        "side": side_name,
                        "thumb_hidden": thumb_hidden,
                        "name_hidden": name_hidden,
                        "gt_id": gt_id,
                        "gt_name": gt_name,
                        "rank_in_topk": rank,
                        "decision_source": mp.decision_source,
                        "ocr_raw_text": mp.ocr_raw_text,
                        "ocr_confidence": round(float(mp.ocr_confidence), 4) if mp.ocr_confidence is not None else None,
                        "name_wh": nwh,
                        "split_strips": len(strips),
                        "is_truncated": is_trunc,
                        "thumb_is_real": thumb_is_real,
                        "top_3": [
                            {
                                "id": c.id,
                                "name": c.name,
                                "conf": round(float(c.confidence), 4),
                                "vis_prob": round(float(c.visual_prob), 4) if c.visual_prob is not None else None,
                                "vis_cos": round(float(c.visual_cosine), 4) if c.visual_cosine is not None else None,
                                "ocr_score": round(float(c.ocr_score), 4) if c.ocr_score is not None else None,
                            }
                            for c in mp.top_k[:3]
                        ],
                        "winner_7feat": _cand_features(eng, mp, win_cand, vis_margin, top_vis_id, thumb_is_real),
                        "gt_7feat": _cand_features(eng, mp, gt_cand, vis_margin, top_vis_id, thumb_is_real),
                    }
                    if rank is not None and rank <= 3:
                        ocr_rank23.append(entry)
                    else:
                        if save_crops and name_crop is not None and name_crop.size > 0 and not name_hidden:
                            out_p = crops_dir / "ocr_miss" / f"{rec_idx:03d}_{img_name}_{side_name}_{gt_id}.png"
                            _save_name_crop_panel(name_crop, out_p)
                            entry["crop_file"] = str(out_p)
                        ocr_out_top3.append(entry)

    report = {
        "device": device,
        "provider": eng.provider,
        "num_images": len(records),
        "counts": {
            "ocr_rescue_rank23": len(ocr_rank23),
            "ocr_rescue_out_top3_all": len(ocr_out_top3),
            "ocr_rescue_out_top3_visname": sum(1 for x in ocr_out_top3 if not x["name_hidden"]),
            "ocr_rescue_double_hidden": sum(1 for x in ocr_out_top3 if x["name_hidden"]),
            "robux_misses": len(robux_misses),
            "missed_detections": len(missed_detections),
        },
        "ocr_rescue_rank23": ocr_rank23,
        "ocr_rescue_out_top3": ocr_out_top3,
        "robux_misses": robux_misses,
        "missed_detections": missed_detections,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"error_audit_{device}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"# Error Audit Report (`{device}` / `{eng.provider}`)",
        "",
        f"- **OCR Rescue Rank-2/3 Misses:** {len(ocr_rank23)}",
        f"- **OCR Rescue Out-of-Top-3 (Visible Name):** {report['counts']['ocr_rescue_out_top3_visname']} "
        f"(+{report['counts']['ocr_rescue_double_hidden']} double-hidden)",
        f"- **Robux Misses:** {len(robux_misses)}",
        f"- **Missed Card Detections:** {len(missed_detections)}",
        "",
        "## 1. OCR Rescue Rank-2/3 Misses",
    ]
    for e in ocr_rank23:
        w0 = e["top_3"][0] if e["top_3"] else {}
        md_lines.append(
            f"- `[{e['image']}:{e['side']}]` GT=`{e['gt_name']}` (rank {e['rank_in_topk']}) vs "
            f"Pred=`{w0.get('name')}` | raw=`{e['ocr_raw_text']!r}` (conf={e['ocr_confidence']}, "
            f"strips={e['split_strips']}, trunc={e['is_truncated']}, win7={e['winner_7feat']}, gt7={e['gt_7feat']})"
        )
    md_lines.extend(["", "## 2. OCR Rescue Out-of-Top-3 (Visible Name)"])
    for e in [x for x in ocr_out_top3 if not x["name_hidden"]]:
        w0 = e["top_3"][0] if e["top_3"] else {}
        md_lines.append(
            f"- `[{e['image']}:{e['side']}]` GT=`{e['gt_name']}` | Pred=`{w0.get('name')}` | "
            f"raw=`{e['ocr_raw_text']!r}` (conf={e['ocr_confidence']}, wh={e['name_wh']}, strips={e['split_strips']})"
        )
    md_lines.extend(["", "## 3. Robux Misses"])
    for e in robux_misses:
        md_lines.append(
            f"- `[{e['image']}:{e['side']}]` GT=`{e['gt_robux']}` Pred=`{e['pred_robux']}` | "
            f"raw=`{e['raw_text']!r}` (conf={e['confidence']}, wh={e['value_wh']}, chars={e['char_confidences']})"
        )
    md_lines.extend(["", "## 4. Missed Card Detections"])
    for e in missed_detections:
        md_lines.append(
            f"- `[{e['image']}:{e['side']}]` GT=`{e['gt_name']}` (thumb_hid={e['thumb_hidden']}, name_hid={e['name_hidden']}, "
            f"res={e['image_wh']}, cards={e['side_detected_cards']}/{e['side_gt_cards']}) | raw_yolo={e['best_raw_yolo_lt012']}"
        )

    md_path = output_dir / f"error_audit_{device}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote audit JSON -> {json_path}")
    print(f"Wrote audit MD   -> {md_path}")
    print("Counts:", json.dumps(report["counts"]))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit failure slices on Proofreader eval manifests.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("src/proofreader/train/dataset/eval_test/annotations_val.jsonl"),
    )
    parser.add_argument("--device", type=str, default="tensorrt")
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("scratch/error_audit"))
    parser.add_argument("--no-crops", action="store_true")
    args = parser.parse_args()
    run_audit(
        args.manifest,
        device=args.device,
        bundle_dir=args.bundle_dir,
        output_dir=args.output_dir,
        save_crops=not args.no_crops,
    )


if __name__ == "__main__":
    main()
