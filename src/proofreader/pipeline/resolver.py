from __future__ import annotations

from dataclasses import dataclass, field
import statistics
from typing import Iterable, Optional

from ..schema import Detection, SplitMethod


@dataclass
class ResolvedCard:
    card: Detection
    thumb: Optional[Detection] = None
    name: Optional[Detection] = None


@dataclass
class ResolvedRobuxBox:
    line: Detection
    value: Optional[Detection] = None


@dataclass
class ResolvedTradeLayout:
    outgoing_cards: list[ResolvedCard] = field(default_factory=list)
    incoming_cards: list[ResolvedCard] = field(default_factory=list)
    outgoing_robux: Optional[ResolvedRobuxBox] = None
    incoming_robux: Optional[ResolvedRobuxBox] = None
    split_y: float = 0.0
    split_method: SplitMethod = "single_side"
    median_card_height: float = 0.0


def compute_iou(box1: tuple[int, int, int, int], box2: tuple[int, int, int, int]) -> float:
    b1x1, b1y1, b1x2, b1y2 = box1
    b2x1, b2y1, b2x2, b2y2 = box2

    ix1, iy1 = max(b1x1, b2x1), max(b1y1, b2y1)
    ix2, iy2 = min(b1x2, b2x2), min(b1y2, b2y2)

    inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area1 = max(0, b1x2 - b1x1) * max(0, b1y2 - b1y1)
    area2 = max(0, b2x2 - b2x1) * max(0, b2y2 - b2y1)
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def compute_ioa(child: tuple[int, int, int, int], parent: tuple[int, int, int, int]) -> float:
    cx1, cy1, cx2, cy2 = child
    px1, py1, px2, py2 = parent

    ix1, iy1 = max(cx1, px1), max(cy1, py1)
    ix2, iy2 = min(cx2, px2), min(cy2, py2)

    inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    child_area = max(0, cx2 - cx1) * max(0, cy2 - cy1)
    return inter_area / child_area if child_area > 0 else 0.0


def _deduplicate_by_iou(detections: Iterable[Detection], iou_threshold: float = 0.5) -> list[Detection]:
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        if any(compute_iou(det.bbox_xyxy, acc.bbox_xyxy) > iou_threshold for acc in kept):
            continue
        kept.append(det)
    return kept


def _center_y(det: Detection) -> float:
    return (det.bbox_xyxy[1] + det.bbox_xyxy[3]) / 2.0


def _assign_children_1to1(
    parents: list[Detection],
    children: list[Detection],
    min_ioa: float = 0.5,
) -> dict[int, Detection]:
    """Assign each child box to at most one parent box maximizing IoA * confidence."""
    candidates: list[tuple[float, float, int, int]] = []
    for p_idx, parent in enumerate(parents):
        for c_idx, child in enumerate(children):
            ioa = compute_ioa(child.bbox_xyxy, parent.bbox_xyxy)
            if ioa > min_ioa:
                score = ioa * child.confidence
                candidates.append((score, ioa, p_idx, c_idx))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

    assigned: dict[int, Detection] = {}
    claimed_children: set[int] = set()
    for _, _, p_idx, c_idx in candidates:
        if p_idx in assigned or c_idx in claimed_children:
            continue
        assigned[p_idx] = children[c_idx]
        claimed_children.add(c_idx)
    return assigned


def _sort_reading_order(cards: list[ResolvedCard], row_tolerance: float) -> list[ResolvedCard]:
    if not cards:
        return []
    ordered = sorted(cards, key=lambda c: c.card.bbox_xyxy[1])
    rows: list[list[ResolvedCard]] = [[ordered[0]]]
    for card in ordered[1:]:
        prev_y = rows[-1][-1].card.bbox_xyxy[1]
        curr_y = card.card.bbox_xyxy[1]
        if abs(curr_y - prev_y) < row_tolerance:
            rows[-1].append(card)
        else:
            rows.append([card])

    result: list[ResolvedCard] = []
    for row in rows:
        row.sort(key=lambda c: c.card.bbox_xyxy[0])
        result.extend(row)
    return result


class SpatialResolver:
    """Header-first, scale-invariant spatial organizer with 1-to-1 child matching and grid-prior recovery."""

    _DEFAULT_THUMB_REL = (0.021, 0.000, 0.958, 0.625)
    _DEFAULT_NAME_REL = (0.103, 0.608, 0.882, 0.207)
    _DEFAULT_ROBUX_VAL_REL = (0.850, 0.100, 0.150, 0.800)

    def __init__(
        self,
        nms_iou: float = 0.5,
        child_min_ioa: float = 0.5,
        recover_missing_rois: bool = False,
    ):
        self.nms_iou = nms_iou
        self.child_min_ioa = child_min_ioa
        self.recover_missing_rois = recover_missing_rois

    @staticmethod
    def _is_valid_gap_split(below_sorted: list[Detection], split_idx: int) -> bool:
        """Prevent splitting solely between a side's cards and its own trailing robux_line."""
        above = below_sorted[: split_idx + 1]
        below = below_sorted[split_idx + 1 :]
        if any(p.label == "item_card" for p in below):
            return True
        has_robux_above = any(p.label == "robux_line" for p in above)
        has_robux_below = any(p.label == "robux_line" for p in below)
        return has_robux_above and has_robux_below

    @staticmethod
    def _clip_det(
        cls_id: int,
        label: str,
        box: tuple[int, int, int, int],
        image_size: Optional[tuple[int, int]],
        confidence: float = 0.0,
    ) -> Optional[Detection]:
        x1, y1, x2, y2 = box
        if image_size is not None and image_size[0] > 0 and image_size[1] > 0:
            iw, ih = int(image_size[0]), int(image_size[1])
            x1 = max(0, min(iw - 1, x1))
            y1 = max(0, min(ih - 1, y1))
            x2 = max(x1 + 1, min(iw, x2))
            y2 = max(y1 + 1, min(ih, y2))
        else:
            iw, ih = max(1, x2), max(1, y2)
        if (x2 - x1) < 4 or (y2 - y1) < 4:
            return None
        return Detection(
            class_id=cls_id,
            label=label,
            confidence=confidence,
            bbox_xyxy=(x1, y1, x2, y2),
            bbox_norm=(x1 / float(iw), y1 / float(ih), x2 / float(iw), y2 / float(ih)),
        )

    @staticmethod
    def _apply_rel_box(
        parent_box: tuple[int, int, int, int], rel: tuple[float, float, float, float]
    ) -> tuple[int, int, int, int]:
        px1, py1, px2, py2 = parent_box
        pw = max(1.0, float(px2 - px1))
        ph = max(1.0, float(py2 - py1))
        rx, ry, rw, rh = rel
        return (
            int(round(px1 + rx * pw)),
            int(round(py1 + ry * ph)),
            int(round(px1 + (rx + rw) * pw)),
            int(round(py1 + (ry + rh) * ph)),
        )

    @staticmethod
    def _admit_intra_panel(
        detections: list[Detection],
        anchor_conf: float,
        intra_conf: float = 0.12,
    ) -> list[Detection]:
        """Keep >= anchor_conf anchors, [intra_conf, anchor_conf) panel boxes, and strict B4 grid slots."""
        anchors = [d for d in detections if d.confidence >= anchor_conf]
        low_cands = [d for d in detections if d.confidence < anchor_conf]
        if not low_cands:
            return anchors
        panel_boxes = [
            d for d in anchors if d.label in ("item_card", "robux_line", "outgoing_header", "incoming_header")
        ]
        if not panel_boxes:
            return anchors

        px1 = min(d.bbox_xyxy[0] for d in panel_boxes)
        py1 = min(d.bbox_xyxy[1] for d in panel_boxes)
        px2 = max(d.bbox_xyxy[2] for d in panel_boxes)
        py2 = max(d.bbox_xyxy[3] for d in panel_boxes)

        anchor_cards = [d for d in anchors if d.label == "item_card"]
        med_cw = float(statistics.median([max(1, c.bbox_xyxy[2] - c.bbox_xyxy[0]) for c in anchor_cards])) if anchor_cards else max(80.0, 0.15 * (px2 - px1))
        med_ch = float(statistics.median([max(1, c.bbox_xyxy[3] - c.bbox_xyxy[1]) for c in anchor_cards])) if anchor_cards else max(80.0, 0.25 * (py2 - py1))
        anchor_lines = [d for d in anchors if d.label == "robux_line"]

        # Grid envelope covers up to ~4 card columns & full two-sided trade stack
        env_x1 = px1 - 0.6 * med_cw
        env_y1 = py1 - 0.35 * med_ch
        env_x2 = max(float(px2) + 1.2 * med_cw, px1 + 4.2 * med_cw)
        env_y2 = max(float(py2) + 1.3 * med_ch, py1 + 2.6 * med_ch)

        admitted = list(anchors)
        all_card_parents = list(anchor_cards)
        grid_children = [
            d for d in detections if d.label in ("item_thumb", "item_name") and d.confidence >= 0.03
        ]
        # First admit intra-panel low-conf item_cards & robux_lines so child matching can pair them too
        for d in sorted(low_cands, key=lambda x: x.confidence, reverse=True):
            cx = 0.5 * (d.bbox_xyxy[0] + d.bbox_xyxy[2])
            cy = 0.5 * (d.bbox_xyxy[1] + d.bbox_xyxy[3])
            bw = max(1, d.bbox_xyxy[2] - d.bbox_xyxy[0])
            bh = max(1, d.bbox_xyxy[3] - d.bbox_xyxy[1])
            if d.label == "item_card" and anchor_cards:
                if d.confidence >= intra_conf:
                    if (
                        env_x1 <= cx <= env_x2
                        and env_y1 <= cy <= env_y2
                        and 0.45 * med_cw <= bw <= 1.75 * med_cw
                        and 0.45 * med_ch <= bh <= 1.75 * med_ch
                        and not any(compute_iou(d.bbox_xyxy, ac.bbox_xyxy) > 0.35 for ac in all_card_parents)
                    ):
                        admitted.append(d)
                        all_card_parents.append(d)
                elif (
                    d.confidence >= 0.04
                    and len(anchor_cards) >= 2
                    and 0.75 * med_cw <= bw <= 1.25 * med_cw
                    and not any(compute_iou(d.bbox_xyxy, ac.bbox_xyxy) > 0.30 for ac in all_card_parents)
                ):
                    row = [
                        a for a in anchor_cards if abs(d.bbox_xyxy[1] - a.bbox_xyxy[1]) <= 0.30 * med_ch
                    ]
                    if len(row) >= 2:
                        row_cxs = sorted(0.5 * (a.bbox_xyxy[0] + a.bbox_xyxy[2]) for a in row)
                        in_gap = row_cxs[0] < cx < row_cxs[-1]
                        has_child = any(
                            compute_ioa(ch.bbox_xyxy, d.bbox_xyxy) > 0.50 for ch in grid_children
                        )
                        if in_gap or (
                            has_child and min(abs(cx - rcx) for rcx in row_cxs) <= 1.45 * med_cw
                        ):
                            admitted.append(d)
                            all_card_parents.append(d)
            elif d.label == "robux_line" and d.confidence >= intra_conf:
                if (
                    px1 - 0.3 * med_cw <= cx <= max(float(px2), px1 + 4.5 * med_cw)
                    and py1 <= cy <= env_y2 + 0.5 * med_ch
                    and not any(compute_iou(d.bbox_xyxy, al.bbox_xyxy) > 0.35 for al in anchor_lines)
                ):
                    admitted.append(d)
                    anchor_lines.append(d)

        # Then admit low-conf child boxes cleanly inside parent cards / robux lines
        for d in low_cands:
            if d.label in ("item_thumb", "item_name"):
                if d.confidence >= intra_conf:
                    if any(compute_ioa(d.bbox_xyxy, c.bbox_xyxy) > 0.45 for c in all_card_parents):
                        admitted.append(d)
                else:
                    if any(
                        c.confidence < intra_conf and compute_ioa(d.bbox_xyxy, c.bbox_xyxy) > 0.45
                        for c in all_card_parents
                    ):
                        admitted.append(d)
            elif d.label == "robux_value" and d.confidence >= intra_conf:
                if any(compute_ioa(d.bbox_xyxy, ln.bbox_xyxy) > 0.45 for ln in anchor_lines):
                    admitted.append(d)
        return admitted

    @staticmethod
    def _cap_side_cards(
        cards: list[ResolvedCard],
        row_tolerance: float,
        max_items: int = 4,
    ) -> list[ResolvedCard]:
        """Enforce Roblox's 4-slot-per-side limit, keeping highest-confidence real-thumb cards."""
        if len(cards) <= max_items:
            return _sort_reading_order(cards, row_tolerance)
        ranked = sorted(
            cards,
            key=lambda c: (
                c.thumb is not None and c.thumb.confidence > 0.0,
                c.card.confidence,
            ),
            reverse=True,
        )[:max_items]
        return _sort_reading_order(ranked, row_tolerance)

    @staticmethod
    def _find_inter_panel_edge_gap(
        cards: list[Detection],
        median_card_height: float,
        min_edge_gap_ratio: float = 0.45,
    ) -> Optional[float]:
        """Find a true inter-panel gap between card rows (distinguishing 2x2 grids from 2 sides)."""
        if len(cards) < 2 or median_card_height <= 0.0:
            return None
        ordered = sorted(cards, key=lambda c: _center_y(c))
        running_max_y2 = float(ordered[0].bbox_xyxy[3])
        best_gap = 0.0
        best_split: Optional[float] = None
        min_gap = min_edge_gap_ratio * median_card_height
        for idx in range(1, len(ordered)):
            curr_y1 = float(ordered[idx].bbox_xyxy[1])
            edge_gap = curr_y1 - running_max_y2
            if edge_gap > best_gap and edge_gap >= min_gap:
                best_gap = edge_gap
                best_split = 0.5 * (running_max_y2 + curr_y1)
            running_max_y2 = max(running_max_y2, float(ordered[idx].bbox_xyxy[3]))
        return best_split

    def _determine_split(
        self,
        parents: list[Detection],
        incoming_headers: list[Detection],
        outgoing_headers: list[Detection],
        median_card_height: float,
        image_height: int,
    ) -> tuple[float, SplitMethod]:
        best_incoming = max(incoming_headers, key=lambda d: d.confidence, default=None)
        best_outgoing = max(outgoing_headers, key=lambda d: d.confidence, default=None)
        cards_only = [p for p in parents if p.label == "item_card"]

        if incoming_headers:
            # Prefer an incoming_header that genuinely separates cards into both sides
            # (handles misclassified outgoing headers / bottom chrome headers).
            scored_in: list[tuple[bool, bool, float, float]] = []
            for ih in incoming_headers:
                y = float(ih.bbox_xyxy[1])
                n_above = sum(1 for c in cards_only if _center_y(c) < y)
                n_below = len(cards_only) - n_above
                both_non_empty = n_above >= 1 and n_below >= 1
                within_4 = n_above <= 4 and n_below <= 4
                scored_in.append((both_non_empty, within_4, float(ih.confidence), y))
            interior = [row for row in scored_in if row[0]]
            if interior:
                _, _, _, split_y = max(interior, key=lambda r: (r[1], r[2]))
                return split_y, "header_incoming"
            # No header leaves cards on both sides: check for a clear inter-panel edge gap
            # (e.g., outgoing header misclassified as incoming_header above all cards).
            edge_split = self._find_inter_panel_edge_gap(cards_only, median_card_height)
            if edge_split is not None:
                return edge_split, "gap_heuristic"
            assert best_incoming is not None
            return float(best_incoming.bbox_xyxy[1]), "header_incoming"

        # Relative gap threshold anchored to card height (or image height if no cards exist)
        gap_threshold = (
            0.8 * median_card_height
            if median_card_height > 0
            else max(40.0, 0.15 * float(image_height))
        )

        if best_outgoing is not None:
            out_y1 = float(best_outgoing.bbox_xyxy[1])
            below = sorted(
                (p for p in parents if _center_y(p) >= out_y1),
                key=_center_y,
            )
            if len(below) > 1:
                y_centers = [_center_y(p) for p in below]
                best_gap = 0.0
                best_split = 0.0
                best_idx = -1
                for idx in range(len(y_centers) - 1):
                    gap = y_centers[idx + 1] - y_centers[idx]
                    if gap > best_gap and self._is_valid_gap_split(below, idx):
                        best_gap = gap
                        best_split = (y_centers[idx] + y_centers[idx + 1]) / 2.0
                        best_idx = idx
                if best_idx >= 0 and best_gap > gap_threshold:
                    return best_split, "gap_heuristic"

            # No valid large split below outgoing_header -> treat as outgoing-only trade
            fallback_bottom = float(image_height) if image_height > 0 else (
                max((float(p.bbox_xyxy[3]) for p in parents), default=out_y1) + 1.0
            )
            return fallback_bottom, "header_outgoing"

        # Neither header is visible: check parent vertical gap heuristic
        sorted_parents = sorted(parents, key=_center_y)
        if len(sorted_parents) > 1:
            y_centers = [_center_y(p) for p in sorted_parents]
            best_gap = 0.0
            best_split = 0.0
            best_idx = -1
            for idx in range(len(y_centers) - 1):
                gap = y_centers[idx + 1] - y_centers[idx]
                if gap > best_gap and self._is_valid_gap_split(sorted_parents, idx):
                    best_gap = gap
                    best_split = (y_centers[idx] + y_centers[idx + 1]) / 2.0
                    best_idx = idx
            if best_idx >= 0 and best_gap > gap_threshold:
                return best_split, "gap_heuristic"

        # Single cluster (or empty) without headers: scale-relative midline fallback
        if image_height > 0:
            return 0.5 * float(image_height), "gap_heuristic"
        if sorted_parents:
            return _center_y(sorted_parents[-1]) + 1.0, "single_side"
        return 0.0, "single_side"

    def resolve(
        self,
        detections: list[Detection],
        image_size: Optional[tuple[int, int]] = None,
        anchor_conf: Optional[float] = None,
    ) -> ResolvedTradeLayout:
        image_height = image_size[1] if image_size else 0
        if anchor_conf is not None:
            detections = self._admit_intra_panel(detections, anchor_conf=anchor_conf)

        unique_cards = _deduplicate_by_iou(
            (d for d in detections if d.label == "item_card"),
            iou_threshold=self.nms_iou,
        )
        robux_lines = _deduplicate_by_iou(
            (d for d in detections if d.label == "robux_line"),
            iou_threshold=self.nms_iou,
        )
        robux_values = _deduplicate_by_iou(
            (d for d in detections if d.label == "robux_value"),
            iou_threshold=self.nms_iou,
        )
        thumbs = _deduplicate_by_iou(
            (d for d in detections if d.label == "item_thumb"),
            iou_threshold=self.nms_iou,
        )
        names = _deduplicate_by_iou(
            (d for d in detections if d.label == "item_name"),
            iou_threshold=self.nms_iou,
        )
        # Cross-class header suppression: keep only higher-confidence header when labels overlap
        raw_headers = sorted(
            (d for d in detections if d.label in ("incoming_header", "outgoing_header")),
            key=lambda d: d.confidence,
            reverse=True,
        )
        kept_headers = _deduplicate_by_iou(raw_headers, iou_threshold=0.35)
        incoming_headers = [d for d in kept_headers if d.label == "incoming_header"]
        outgoing_headers = [d for d in kept_headers if d.label == "outgoing_header"]

        card_heights = [max(1, c.bbox_xyxy[3] - c.bbox_xyxy[1]) for c in unique_cards]
        median_card_height = float(statistics.median(card_heights)) if card_heights else 0.0
        row_tolerance = 0.5 * median_card_height if median_card_height > 0 else 16.0

        parents = unique_cards + robux_lines
        split_y, split_method = self._determine_split(
            parents=parents,
            incoming_headers=incoming_headers,
            outgoing_headers=outgoing_headers,
            median_card_height=median_card_height,
            image_height=image_height,
        )

        # 1-to-1 child assignment across deduplicated cards and robux lines
        thumb_assign = _assign_children_1to1(unique_cards, thumbs, min_ioa=self.child_min_ioa)
        name_assign = _assign_children_1to1(unique_cards, names, min_ioa=self.child_min_ioa)
        robux_val_assign = _assign_children_1to1(robux_lines, robux_values, min_ioa=self.child_min_ioa)

        # Recover confident orphan item_name boxes whose parent item_card was missed (e.g. tooltip occlusion)
        if self.recover_missing_rois:
            claimed_names = {id(v) for v in name_assign.values()}
            for nm in names:
                if id(nm) in claimed_names or nm.confidence < 0.45:
                    continue
                if any(compute_ioa(nm.bbox_xyxy, c.bbox_xyxy) > 0.30 for c in unique_cards):
                    continue
                if any(compute_ioa(nm.bbox_xyxy, ln.bbox_xyxy) > 0.30 for ln in robux_lines):
                    continue
                nx1, ny1, nx2, ny2 = nm.bbox_xyxy
                pad_x = max(2, int(round(0.05 * max(1, nx2 - nx1))))
                pad_y = max(2, int(round(0.15 * max(1, ny2 - ny1))))
                syn_card = self._clip_det(
                    0,
                    "item_card",
                    (nx1 - pad_x, ny1 - pad_y, nx2 + pad_x, ny2 + pad_y),
                    image_size,
                    nm.confidence,
                )
                if syn_card is not None:
                    new_idx = len(unique_cards)
                    unique_cards.append(syn_card)
                    name_assign[new_idx] = nm

        thumb_rel = self._DEFAULT_THUMB_REL
        name_rel = self._DEFAULT_NAME_REL
        rbx_rel = self._DEFAULT_ROBUX_VAL_REL
        if self.recover_missing_rois:
            # Estimate screenshot-specific geometry from detected sibling cards/lines
            t_rels = []
            n_rels = []
            for idx, card in enumerate(unique_cards):
                cx1, cy1, cx2, cy2 = card.bbox_xyxy
                cw, ch = max(1.0, float(cx2 - cx1)), max(1.0, float(cy2 - cy1))
                th = thumb_assign.get(idx)
                if th is not None:
                    tx1, ty1, tx2, ty2 = th.bbox_xyxy
                    t_rels.append(((tx1 - cx1) / cw, (ty1 - cy1) / ch, (tx2 - tx1) / cw, (ty2 - ty1) / ch))
                nm = name_assign.get(idx)
                if nm is not None:
                    nx1, ny1, nx2, ny2 = nm.bbox_xyxy
                    if (ny1 - cy1) / ch >= 0.45:
                        n_rels.append(((nx1 - cx1) / cw, (ny1 - cy1) / ch, (nx2 - nx1) / cw, (ny2 - ny1) / ch))
            if t_rels:
                thumb_rel = tuple(float(statistics.median(r[k] for r in t_rels)) for k in range(4))
            if n_rels:
                name_rel = tuple(float(statistics.median(r[k] for r in n_rels)) for k in range(4))
            r_rels = []
            for idx, line in enumerate(robux_lines):
                val = robux_val_assign.get(idx)
                if val is not None:
                    lx1, ly1, lx2, ly2 = line.bbox_xyxy
                    vx1, vy1, vx2, vy2 = val.bbox_xyxy
                    lw, lh = max(1.0, float(lx2 - lx1)), max(1.0, float(ly2 - ly1))
                    r_rels.append(((vx1 - lx1) / lw, (vy1 - ly1) / lh, (vx2 - vx1) / lw, (vy2 - vy1) / lh))
            if r_rels:
                rbx_rel = tuple(float(statistics.median(r[k] for r in r_rels)) for k in range(4))

        outgoing_cards: list[ResolvedCard] = []
        incoming_cards: list[ResolvedCard] = []
        for idx, card in enumerate(unique_cards):
            thumb_det = thumb_assign.get(idx)
            name_det = name_assign.get(idx)
            if self.recover_missing_rois:
                cx1, cy1, cx2, cy2 = card.bbox_xyxy
                cw, ch = max(1, cx2 - cx1), max(1, cy2 - cy1)
                if thumb_det is None and ch >= 0.85 * cw:
                    cand_tbox = self._apply_rel_box(card.bbox_xyxy, thumb_rel)
                    tw_cand = max(1, cand_tbox[2] - cand_tbox[0])
                    th_cand = max(1, cand_tbox[3] - cand_tbox[1])
                    if th_cand >= 0.60 * tw_cand:
                        thumb_det = self._clip_det(1, "item_thumb", cand_tbox, image_size, 0.0)
                if name_det is None:
                    if thumb_det is not None and not n_rels:
                        ty2 = thumb_det.bbox_xyxy[3]
                        if ty2 < cy1 + int(round(0.75 * ch)):
                            cand_nbox = (cx1 + int(round(0.08 * cw)), ty2, cx1 + int(round(0.95 * cw)), min(cy2, ty2 + max(10, int(round(0.28 * ch)))))
                            name_det = self._clip_det(2, "item_name", cand_nbox, image_size, 0.0)
                    if name_det is None:
                        if ch < 0.85 * cw:
                            # Collapsed text-only card: entire interior holds the item name strip
                            name_det = self._clip_det(2, "item_name", (cx1 + 2, cy1 + 2, cx2 - 2, cy2 - 2), image_size, 0.0)
                        else:
                            name_det = self._clip_det(2, "item_name", self._apply_rel_box(card.bbox_xyxy, name_rel), image_size, 0.0)
            resolved = ResolvedCard(
                card=card,
                thumb=thumb_det,
                name=name_det,
            )
            if _center_y(card) < split_y:
                outgoing_cards.append(resolved)
            else:
                incoming_cards.append(resolved)

        outgoing_cards = self._cap_side_cards(outgoing_cards, row_tolerance)
        incoming_cards = self._cap_side_cards(incoming_cards, row_tolerance)

        outgoing_robux: Optional[ResolvedRobuxBox] = None
        incoming_robux: Optional[ResolvedRobuxBox] = None
        claimed_val_boxes = set()
        # Filter weak robux_line detections (e.g., Total RAP/Value bars misclassified as Robux rows)
        valid_robux_lines = [ln for ln in robux_lines if ln.confidence >= 0.40]
        # Pass 1: strict IoA pairing (robux_lines are sorted by confidence descending)
        for idx, line in enumerate(robux_lines):
            if line.confidence < 0.40:
                continue
            val_box = robux_val_assign.get(idx)
            if val_box is None:
                continue
            claimed_val_boxes.add(val_box.bbox_xyxy)
            resolved_robux = ResolvedRobuxBox(line=line, value=val_box)
            if _center_y(line) < split_y:
                if outgoing_robux is None:
                    outgoing_robux = resolved_robux
            else:
                if incoming_robux is None:
                    incoming_robux = resolved_robux

        # Pass 2: associate unclaimed robux_values that slightly protrude past a real robux_line
        if self.recover_missing_rois:
            for line in valid_robux_lines:
                is_out = _center_y(line) < split_y
                if (is_out and outgoing_robux is not None) or (not is_out and incoming_robux is not None):
                    continue
                lx1, ly1, lx2, ly2 = line.bbox_xyxy
                lh = max(1, ly2 - ly1)
                best_val: Optional[Detection] = None
                for val in robux_values:
                    if val.bbox_xyxy in claimed_val_boxes or val.confidence < 0.25:
                        continue
                    vx1, vy1, vx2, vy2 = val.bbox_xyxy
                    v_ov = max(0, min(ly2, vy2) - max(ly1, vy1)) / float(max(1, min(lh, vy2 - vy1)))
                    ioa_l = compute_ioa(val.bbox_xyxy, line.bbox_xyxy)
                    if ioa_l >= 0.25 or (v_ov >= 0.50 and lx1 <= vx1 <= lx2 + 2 * lh and vx2 <= lx2 + 4 * lh):
                        if best_val is None or val.confidence > best_val.confidence:
                            best_val = val
                if best_val is not None:
                    claimed_val_boxes.add(best_val.bbox_xyxy)
                    rb = ResolvedRobuxBox(line=line, value=best_val)
                    if is_out:
                        outgoing_robux = rb
                    else:
                        incoming_robux = rb

            # Pass 3: recover very confident robux_line rows whose robux_value box was missed
            for line in valid_robux_lines:
                if line.confidence < 0.85:
                    continue
                is_out = _center_y(line) < split_y
                if (is_out and outgoing_robux is not None) or (not is_out and incoming_robux is not None):
                    continue
                syn_val = self._clip_det(
                    4, "robux_value", self._apply_rel_box(line.bbox_xyxy, rbx_rel), image_size, 0.0
                )
                if syn_val is not None:
                    rb = ResolvedRobuxBox(line=line, value=syn_val)
                    if is_out:
                        outgoing_robux = rb
                    else:
                        incoming_robux = rb

            # Pass 4: recover only very confident truly-orphan robux_value detections
            # (rejects mid-confidence USD/Total Value rows lacking any robux_line anchor)
            for val in robux_values:
                if val.bbox_xyxy in claimed_val_boxes or val.confidence < 0.82:
                    continue
                is_out = _center_y(val) < split_y
                if is_out and outgoing_robux is None:
                    lx1 = max(0, val.bbox_xyxy[0] - max(40, (val.bbox_xyxy[2] - val.bbox_xyxy[0]) * 4))
                    syn_line = self._clip_det(3, "robux_line", (lx1, val.bbox_xyxy[1] - 4, val.bbox_xyxy[2] + 4, val.bbox_xyxy[3] + 4), image_size, val.confidence)
                    if syn_line is not None:
                        outgoing_robux = ResolvedRobuxBox(line=syn_line, value=val)
                elif not is_out and incoming_robux is None:
                    lx1 = max(0, val.bbox_xyxy[0] - max(40, (val.bbox_xyxy[2] - val.bbox_xyxy[0]) * 4))
                    syn_line = self._clip_det(3, "robux_line", (lx1, val.bbox_xyxy[1] - 4, val.bbox_xyxy[2] + 4, val.bbox_xyxy[3] + 4), image_size, val.confidence)
                    if syn_line is not None:
                        incoming_robux = ResolvedRobuxBox(line=syn_line, value=val)

        return ResolvedTradeLayout(
            outgoing_cards=outgoing_cards,
            incoming_cards=incoming_cards,
            outgoing_robux=outgoing_robux,
            incoming_robux=incoming_robux,
            split_y=split_y,
            split_method=split_method,
            median_card_height=median_card_height,
        )
