from __future__ import annotations

import os
from pathlib import Path
from platformdirs import user_cache_dir

APP_NAME = "rbx-proofreader"
VERSION_TAG = "v2.0.0"
BASE_URL = "https://github.com/lucacrose/proofreader"

# Class labels matching YOLO26n training config (src/proofreader/train/config/data.yaml)
CLASS_NAMES: dict[int, str] = {
    0: "item_card",
    1: "item_thumb",
    2: "item_name",
    3: "robux_line",
    4: "robux_value",
    5: "outgoing_header",
    6: "incoming_header",
}

# Inference defaults & fast-path thresholds
DEFAULT_CONF_THRESHOLD = 0.25
INTRA_PANEL_CONF_THRESHOLD = 0.12
GRID_PRIOR_CONF_THRESHOLD = 0.03
DEFAULT_NMS_IOU_THRESHOLD = 0.45
DEFAULT_TOP_K = 3
CANDIDATE_POOL_K = 10

FASTPATH_PROB_THRESHOLD = 0.95
FASTPATH_COSINE_THRESHOLD = 0.75
FASTPATH_MARGIN_THRESHOLD = 0.15

FUZZY_MATCH_CONFIDENCE_THRESHOLD = 60.0
MIN_ACCEPTANCE_CONFIDENCE = 0.15
OOD_COSINE_THRESHOLD = 0.35
OOD_OCR_THRESHOLD = 0.50

# Embedder & OCR input dimensions
DETECTOR_INPUT_SIZE = (640, 640)
EMBEDDER_INPUT_SIZE = (224, 224)
OCR_INPUT_HEIGHT = 48
OCR_MIN_WIDTH = 16
OCR_MAX_WIDTH = 320


def get_cache_dir() -> Path:
    """Resolve user cache directory lazily without side effects on import."""
    env_override = os.environ.get("PROOFREADER_CACHE_DIR")
    if env_override:
        return Path(env_override).expanduser()
    return Path(user_cache_dir(APP_NAME))


def get_repo_assets_dir() -> Path:
    """Return local repository src/assets path when running from a source checkout."""
    return Path(__file__).resolve().parent.parent / "assets"
