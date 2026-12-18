from __future__ import annotations

from pathlib import Path
import shutil

# Resolves to repo src/ directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent
ASSETS_PATH = BASE_DIR / "assets"
DB_PATH = ASSETS_PATH / "item_database.json"
THUMBNAILS_DIR = ASSETS_PATH / "thumbnails"
TRAIN_THUMBNAILS_DIR = ASSETS_PATH / "train_data"
WEIGHTS_DIR = ASSETS_PATH / "weights"

TRAIN_DIR = BASE_DIR / "proofreader" / "train"
DATA_YAML_PATH = TRAIN_DIR / "config" / "data.yaml"
DATASET_ROOT = TRAIN_DIR / "dataset"

EMULATOR_DIR = TRAIN_DIR / "emulator"
TEMPLATES_DIR = EMULATOR_DIR / "templates"
BACKGROUNDS_DIR = EMULATOR_DIR / "backgrounds"
AUGMENTER_PATH = EMULATOR_DIR / "augmenter.js"

TRAINING_CONFIG = {
    "epochs": 240,
    "batch_size": 16,
    "img_size": 640,
    "patience": 20,
    "close_mosaic_epochs": 32,
}

AUGMENTER_CONFIG = {
    "name": {
        "space_chance": 0.15,
        "double_spacing": False,
    },
    "background": {
        "chance": 0.75,
    },
    "recolor": {
        "chance": 0.75,
        "container_min_opacity": 0.3,
        "container_max_opacity": 1.0,
        "text_min_opacity": 0.95,
        "text_max_opacity": 1.0,
    },
    "cards": {
        "name_hide_chance": 0.2,
        "thumbnail_hide_chance": 0.2,
        "line_height_min": 12,
        "line_height_max": 28,
        "left_offset_min": 0,
        "left_offset_max": 24,
        "top_offset_min": 0,
        "top_offset_max": 12,
        "duplicate_price_line_chance": 0.35,
        "display_serial_chance": 0.5,
    },
    "robux_lines": {
        "colon_suffix_chance": 0.5,
        "duplicate_line_chance": 0.3,
        "hide_chance": 0.25,
    },
    "generator": {
        "aspect_ratio_min": 1.0,
        "aspect_ratio_max": 2.4,
        "width_min": 800,
        "width_max": 2560,
        "height_min": 400,
        "height_max": 1600,
        "mobile_viewport_chance": 0.15,
        "one_sided_chance": 0.12,
        "chat_overlap_chance": 0.25,
        "webp_recompress_chance": 0.25,
        "min_per_class": 15,
        "total_images": 1024,
        "max_workers": 16,
        "train_split_fraction": 0.9,
        "empty_trade_chance": 0.09,
    },
}

if TEMPLATES_DIR.exists():
    TEMPLATE_FILES = [
        str(f.resolve())
        for f in TEMPLATES_DIR.iterdir()
        if f.is_file() and f.name != ".gitkeep"
    ]
else:
    TEMPLATE_FILES = []


def setup_dataset_directories(force_reset: bool = False) -> Path:
    dirs = [
        DATASET_ROOT / "train" / "images",
        DATASET_ROOT / "train" / "labels",
        DATASET_ROOT / "val" / "images",
        DATASET_ROOT / "val" / "labels",
    ]
    if force_reset and DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    return DATASET_ROOT
