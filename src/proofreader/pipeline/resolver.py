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
    """Header-first, scale-invariant spatial organizer with 1-to-1 child matching."""

    def __init__(self, nms_iou: float = 0.5, child_min_ioa: float = 0.5):
        self.nms_iou = nms_iou
        self.child_min_ioa = child_min_ioa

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

        if best_incoming is not None:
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
                for idx in range(len(y_centers) - 1):
                    gap = y_centers[idx + 1] - y_centers[idx]
                    if gap > best_gap:
                        best_gap = gap
                        best_split = (y_centers[idx] + y_centers[idx + 1]) / 2.0
                if best_gap > gap_threshold:
                    return best_split, "gap_heuristic"

            # No large gap below outgoing_header -> treat as outgoing-only trade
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
            for idx in range(len(y_centers) - 1):
                gap = y_centers[idx + 1] - y_centers[idx]
                if gap > best_gap:
                    best_gap = gap
                    best_split = (y_centers[idx] + y_centers[idx + 1]) / 2.0
            if best_gap > gap_threshold:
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
    ) -> ResolvedTradeLayout:
        image_height = image_size[1] if image_size else 0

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
        incoming_headers = [d for d in detections if d.label == "incoming_header"]
        outgoing_headers = [d for d in detections if d.label == "outgoing_header"]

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

        outgoing_cards: list[ResolvedCard] = []
        incoming_cards: list[ResolvedCard] = []
        for idx, card in enumerate(unique_cards):
            resolved = ResolvedCard(
                card=card,
                thumb=thumb_assign.get(idx),
                name=name_assign.get(idx),
            )
            if _center_y(card) < split_y:
                outgoing_cards.append(resolved)
            else:
                incoming_cards.append(resolved)

        outgoing_cards = _sort_reading_order(outgoing_cards, row_tolerance)
        incoming_cards = _sort_reading_order(incoming_cards, row_tolerance)

        outgoing_robux: Optional[ResolvedRobuxBox] = None
        incoming_robux: Optional[ResolvedRobuxBox] = None
        # robux_lines are already sorted by confidence descending; keep highest-confidence per side
        for idx, line in enumerate(robux_lines):
            val_box = robux_val_assign.get(idx)
            if val_box is None:
                continue
            resolved_robux = ResolvedRobuxBox(line=line, value=val_box)
            if _center_y(line) < split_y:
                if outgoing_robux is None:
                    outgoing_robux = resolved_robux
            else:
                if incoming_robux is None:
                    incoming_robux = resolved_robux

        return ResolvedTradeLayout(
            outgoing_cards=outgoing_cards,
            incoming_cards=incoming_cards,
            outgoing_robux=outgoing_robux,
            incoming_robux=incoming_robux,
            split_y=split_y,
            split_method=split_method,
            median_card_height=median_card_height,
        )
