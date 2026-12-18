import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from proofreader.assets import AssetManager, compute_sha256, verify_sha256
from proofreader.pipeline.detector import ONNXDetector, _letterbox
from proofreader.pipeline.fusion import FusionConfig, MultimodalFusion, VisualMatchResult
from proofreader.pipeline.ocr import ONNXTextRecognizer, _split_multiline_crop
from proofreader.runtime.backend import RuntimeBackend


class TestRuntimeBackend(unittest.TestCase):
    def test_provider_selection_and_aliases(self):
        cpu_backend = RuntimeBackend(device="cpu", precision="auto")
        self.assertEqual(cpu_backend.selection.provider, "CPUExecutionProvider")
        self.assertEqual(cpu_backend.selection.bundle_precision, "int8")

        auto_backend = RuntimeBackend(device="auto", precision="auto")
        self.assertIn(auto_backend.selection.provider, auto_backend.available_providers)
        if auto_backend.selection.provider in (
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CoreMLExecutionProvider",
            "DmlExecutionProvider",
        ):
            self.assertEqual(auto_backend.selection.bundle_precision, "fp16")

        with self.assertRaises(ValueError):
            RuntimeBackend(device="nonexistent_device")


class TestDetectorPostprocess(unittest.TestCase):
    def test_letterbox_and_end2end_postprocess(self):
        img = np.zeros((400, 800, 3), dtype=np.uint8)
        padded, scale, (pad_x, pad_y) = _letterbox(img, (640, 640))
        self.assertEqual(padded.shape, (640, 640, 3))
        self.assertAlmostEqual(scale, 0.8)
        self.assertEqual(pad_x, 0)
        self.assertEqual(pad_y, 160)

        det = ONNXDetector.__new__(ONNXDetector)
        det.class_names = {0: "item_card", 6: "incoming_header"}
        det.nms_iou_threshold = 0.45

        # Box in original coords: (100, 50, 300, 250) -> in 640x640 letterbox: (80, 200, 240, 360)
        raw = np.array([[80.0, 200.0, 240.0, 360.0, 0.92, 0.0], [0.0, 0.0, 10.0, 10.0, 0.10, 6.0]], dtype=np.float32)
        dets = det._postprocess_single(raw, 800, 400, scale, pad_x, pad_y, conf_threshold=0.25)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].label, "item_card")
        self.assertEqual(dets[0].bbox_xyxy, (100, 50, 300, 250))


class TestOCRAndMultiline(unittest.TestCase):
    def test_multiline_split_and_masked_robux_ctc(self):
        # Synthetic two-line text image (high horizontal edge intensity on rows 10..22 and 34..46)
        crop = np.full((56, 120, 3), 30, dtype=np.uint8)
        for x in range(10, 100, 6):
            crop[10:22, x : x + 3] = 230
            crop[34:46, x : x + 3] = 230
        strips = _split_multiline_crop(crop)
        self.assertEqual(len(strips), 2)

        rec = ONNXTextRecognizer.__new__(ONNXTextRecognizer)
        rec.vocab = ["<blank>", "0", "1", "2", "A", "B", "O", ","]
        rec.robux_allowed_mask = np.array([True, True, True, True, False, False, False, True])

        # Timesteps where 'O' (idx=6) has slightly higher prob than '0' (idx=1), and 'B' (idx=5) > '2' (idx=3)
        probs = np.array(
            [
                [0.05, 0.35, 0.05, 0.05, 0.05, 0.05, 0.39, 0.01],  # unmasked 'O', masked '0'
                [0.05, 0.05, 0.05, 0.35, 0.05, 0.40, 0.04, 0.01],  # unmasked 'B', masked '2'
                [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.65],  # ','
                [0.05, 0.80, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02],  # '0'
            ],
            dtype=np.float32,
        )
        res = rec._decode_ctc(probs, masked_robux=True)
        self.assertEqual(res.text, "02,0")
        self.assertEqual(ONNXTextRecognizer.parse_robux_int(res.text), 20)
        self.assertEqual(len(res.char_confidences), 4)
        self.assertAlmostEqual(res.confidence, 0.74406878, places=4)


class TestMultimodalFusion(unittest.TestCase):
    def setUp(self):
        self.db = [
            {"id": 101, "name": "Domino Crown", "type": "Asset"},
            {"id": 102, "name": "Clockwork Shades", "type": "Asset"},
            {"id": 103, "name": "Valkyrie Helm", "type": "Asset"},
        ]
        self.fusion = MultimodalFusion(
            item_db=self.db,
            id_to_index={101: 0, 102: 1, 103: 2},
            config=FusionConfig(),
        )

    def test_visual_fastpath_skips_ocr(self):
        vis = VisualMatchResult(
            top_k_ids=[101, 102, 103],
            top_k_probs=[0.98, 0.015, 0.005],
            top_k_cosines=[0.89, 0.45, 0.25],
            visual_margin=0.965,
        )
        pred = self.fusion.fuse_item(
            det_confidence=0.95,
            card_bbox=(0, 0, 100, 200),
            thumb_bbox=(5, 5, 95, 95),
            name_bbox=(5, 100, 95, 130),
            visual=vis,
            ocr_raw_text=None,
            ocr_confidence=None,
            ocr_triggered=False,
            top_k=3,
        )
        self.assertEqual(pred.decision_source, "visual_fastpath")
        self.assertEqual(pred.id, 101)
        self.assertFalse(pred.ocr_triggered)

    def test_ocr_rescues_hidden_thumbnail(self):
        pred = self.fusion.fuse_item(
            det_confidence=0.90,
            card_bbox=(0, 0, 100, 200),
            thumb_bbox=None,
            name_bbox=(5, 100, 95, 130),
            visual=None,
            ocr_raw_text="Clockwrk Shads",
            ocr_confidence=0.92,
            ocr_triggered=True,
            top_k=3,
        )
        self.assertEqual(pred.decision_source, "ocr_only")
        self.assertEqual(pred.id, 102)
        self.assertEqual(pred.name, "Clockwork Shades")


class TestAssetManager(unittest.TestCase):
    def test_local_bundle_sha256_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp)
            names = [
                "detector_fp16.onnx",
                "embedder_fp16.onnx",
                "ocr_rec_fp16.onnx",
                "prototypes.npz",
                "fusion_config.json",
                "ocr_vocab.txt",
                "item_database.json",
            ]
            entries = {}
            for name in names:
                p = bdir / name
                p.write_bytes(b"test-payload-" + name.encode("utf-8"))
                entries[name] = {
                    "filename": name,
                    "size": p.stat().st_size,
                    "sha256": compute_sha256(p),
                }

            manifest = {
                "version": "2.0.0",
                "shared": {
                    "prototypes.npz": entries["prototypes.npz"],
                    "fusion_config.json": entries["fusion_config.json"],
                    "ocr_vocab.txt": entries["ocr_vocab.txt"],
                    "item_database.json": entries["item_database.json"],
                },
                "bundles": {
                    "fp16": {
                        "detector": entries["detector_fp16.onnx"],
                        "embedder": entries["embedder_fp16.onnx"],
                        "ocr_rec": entries["ocr_rec_fp16.onnx"],
                    }
                },
            }
            (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            resolved = AssetManager(bundle_dir=bdir).ensure_bundle(precision="fp16")
            self.assertTrue(verify_sha256(resolved.detector_path, entries["detector_fp16.onnx"]["sha256"]))

            # Corrupt one file and ensure AssetManager rejects it
            (bdir / "embedder_fp16.onnx").write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                AssetManager(bundle_dir=bdir).ensure_bundle(precision="fp16")


if __name__ == "__main__":
    unittest.main()
