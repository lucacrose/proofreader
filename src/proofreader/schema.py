from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

DecisionSource = Literal[
    "visual_fastpath",
    "multimodal_fusion",
    "visual_only",
    "ocr_only",
    "unresolved",
]
SplitMethod = Literal[
    "header_incoming",
    "header_outgoing",
    "gap_heuristic",
    "single_side",
]


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    bbox_norm: tuple[float, float, float, float]


@dataclass
class ItemCandidate:
    id: int
    name: str
    confidence: float
    visual_prob: Optional[float]
    visual_cosine: Optional[float]
    ocr_score: Optional[float]


@dataclass
class ItemPrediction:
    top_k: list[ItemCandidate]
    det_confidence: float
    card_bbox: tuple[int, int, int, int]
    thumb_bbox: Optional[tuple[int, int, int, int]]
    name_bbox: Optional[tuple[int, int, int, int]]
    visual_margin: Optional[float]
    ocr_triggered: bool
    ocr_raw_text: Optional[str]
    ocr_confidence: Optional[float]
    decision_source: DecisionSource

    @property
    def best(self) -> Optional[ItemCandidate]:
        return self.top_k[0] if self.top_k else None

    @property
    def id(self) -> int:
        return self.top_k[0].id if self.top_k else 0

    @property
    def name(self) -> str:
        return self.top_k[0].name if self.top_k else "Unknown"

    @property
    def confidence(self) -> float:
        return self.top_k[0].confidence if self.top_k else 0.0


@dataclass
class RobuxPrediction:
    value: int
    confidence: float
    raw_text: str
    char_confidences: list[float]
    line_bbox: tuple[int, int, int, int]
    value_bbox: tuple[int, int, int, int]
    det_confidence: float
    top_k: list[tuple[int, float]] = field(default_factory=list)


@dataclass
class TradeSidePrediction:
    items: list[ItemPrediction] = field(default_factory=list)
    robux: Optional[RobuxPrediction] = None

    @property
    def item_count(self) -> int:
        return len(self.items)

    @property
    def robux_value(self) -> int:
        return self.robux.value if self.robux else 0


@dataclass
class LatencyBreakdown:
    preprocess_ms: float
    detect_ms: float
    resolve_ms: float
    embed_ms: float
    ocr_ms: float
    fusion_ms: float
    total_ms: float


@dataclass
class TradePrediction:
    outgoing: TradeSidePrediction
    incoming: TradeSidePrediction
    detections: list[Detection]
    split_y: float
    split_method: SplitMethod
    image_size: tuple[int, int]
    model_version: str
    provider: str
    latency: LatencyBreakdown

    def to_dict(self) -> dict:
        return asdict(self)

    def to_legacy_dict(self) -> dict:
        """Backward-compatible v1.x schema."""

        def _side(side: TradeSidePrediction) -> dict:
            return {
                "item_count": len(side.items),
                "robux_value": side.robux_value,
                "items": [{"id": item.id, "name": item.name} for item in side.items],
            }

        return {
            "outgoing": _side(self.outgoing),
            "incoming": _side(self.incoming),
        }
