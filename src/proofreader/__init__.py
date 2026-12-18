from __future__ import annotations

from pathlib import Path
from typing import Optional

from .config import DEFAULT_CONF_THRESHOLD, DEFAULT_TOP_K
from .engine import ImageInput, TradeEngine
from .schema import (
    DecisionSource,
    Detection,
    ItemCandidate,
    ItemPrediction,
    LatencyBreakdown,
    RobuxPrediction,
    SplitMethod,
    TradePrediction,
    TradeSidePrediction,
)

_engines: dict[tuple[str, str, Optional[str]], TradeEngine] = {}


def _get_engine(
    device: str = "auto",
    precision: str = "auto",
    bundle_dir: Optional[Path] = None,
) -> TradeEngine:
    key = (device, precision, str(bundle_dir) if bundle_dir is not None else None)
    if key not in _engines:
        _engines[key] = TradeEngine(
            device=device,
            precision=precision,
            bundle_dir=bundle_dir,
        )
    return _engines[key]


def analyze_trade(
    image: ImageInput,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    device: str = "auto",
    precision: str = "auto",
    bundle_dir: Optional[Path] = None,
) -> TradePrediction:
    return _get_engine(device=device, precision=precision, bundle_dir=bundle_dir).analyze(
        image, conf_threshold=conf_threshold, top_k=top_k
    )


def get_trade_data(
    image_path: ImageInput,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    device: str = "auto",
    precision: str = "auto",
    bundle_dir: Optional[Path] = None,
) -> dict:
    return _get_engine(device=device, precision=precision, bundle_dir=bundle_dir).process_image(
        image_path, conf_threshold
    )


__all__ = [
    "DecisionSource",
    "Detection",
    "ImageInput",
    "ItemCandidate",
    "ItemPrediction",
    "LatencyBreakdown",
    "RobuxPrediction",
    "SplitMethod",
    "TradeEngine",
    "TradePrediction",
    "TradeSidePrediction",
    "analyze_trade",
    "get_trade_data",
]
