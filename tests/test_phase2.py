import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import setup_items
from proofreader.train.emulator import generator


class TestPhase2DataPipeline(unittest.TestCase):
    def test_guaranteed_plan_covers_all_items(self):
        with open(generator.DB_PATH, "r", encoding="utf-8") as f:
            db = json.load(f)
        valid_ids = {
            int(item["id"])
            for item in db
            if (generator.THUMBNAILS_DIR / f"{item['id']}.png").exists()
        }
        plans = generator._build_guaranteed_plan(
            db=db,
            total_images=100,
            min_per_class=2,
            rng=random.Random(123),
            train_fraction=0.9,
        )
        counts: dict[int, int] = {}
        for plan in plans:
            for side in plan["sides"]:
                for it in side:
                    iid = int(it["id"])
                    counts[iid] = counts.get(iid, 0) + 1

        self.assertEqual(set(counts.keys()), valid_ids)
        self.assertGreaterEqual(min(counts.values()), 2)

    def test_augmenter_js_fixed_keys(self):
        js_text = Path(generator.AUGMENTER_PATH).read_text(encoding="utf-8")
        self.assertIn("config.cards.thumbnail_hide_chance", js_text)
        self.assertNotIn("thumb_hide_chance", js_text)
        self.assertIn("config.cards.line_height_max", js_text)
        self.assertNotIn("config.line_height_max", js_text)
        self.assertIn("data-item-id", js_text)

    def test_setup_items_organize_files_accepts_str_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            orig_thumbs = setup_items.THUMBNAILS_DIR
            orig_train = setup_items.TRAIN_THUMBNAILS_DIR
            try:
                setup_items.THUMBNAILS_DIR = tmp_path / "thumbs"
                setup_items.TRAIN_THUMBNAILS_DIR = tmp_path / "train_data"
                setup_items.THUMBNAILS_DIR.mkdir()
                (setup_items.THUMBNAILS_DIR / "12345.png").write_bytes(b"png")
                (setup_items.THUMBNAILS_DIR / "99999.png").write_bytes(b"png")
                setup_items.organize_files({"12345": "Test Hat"})
                self.assertTrue((setup_items.TRAIN_THUMBNAILS_DIR / "12345" / "12345.png").exists())
                self.assertFalse((setup_items.TRAIN_THUMBNAILS_DIR / "99999").exists())
            finally:
                setup_items.THUMBNAILS_DIR = orig_thumbs
                setup_items.TRAIN_THUMBNAILS_DIR = orig_train

    def test_setup_items_requests_png_format(self):
        source = Path(setup_items.__file__).read_text(encoding="utf-8")
        self.assertIn('"format": "Png"', source)
        self.assertNotIn('"format": "webp"', source)


if __name__ == "__main__":
    unittest.main()
