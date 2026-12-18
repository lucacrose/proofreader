import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from proofreader.pipeline.ocr import ONNXTextRecognizer
from proofreader.pipeline.resolver import SpatialResolver
from proofreader.schema import (
    Detection,
    ItemCandidate,
    ItemPrediction,
    LatencyBreakdown,
    RobuxPrediction,
    TradePrediction,
    TradeSidePrediction,
)
import evaluate


def _det(cls_id: int, label: str, x1: int, y1: int, x2: int, y2: int, conf: float = 0.9) -> Detection:
    return Detection(
        class_id=cls_id,
        label=label,
        confidence=conf,
        bbox_xyxy=(x1, y1, x2, y2),
        bbox_norm=(x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0),
    )


class TestSchema(unittest.TestCase):
    def test_schema_properties_and_legacy_dict(self):
        cand1 = ItemCandidate(101, "Domino Crown", 0.97, 0.98, 0.91, None)
        cand2 = ItemCandidate(102, "Clockwork Shades", 0.02, 0.01, 0.42, None)
        item = ItemPrediction(
            top_k=[cand1, cand2],
            det_confidence=0.99,
            card_bbox=(10, 10, 110, 210),
            thumb_bbox=(15, 15, 105, 105),
            name_bbox=(15, 110, 105, 140),
            visual_margin=0.97,
            ocr_triggered=False,
            ocr_raw_text=None,
            ocr_confidence=None,
            decision_source="visual_fastpath",
        )
        robux = RobuxPrediction(
            value=12500,
            confidence=0.99,
            raw_text="12,500",
            char_confidences=[0.99] * 6,
            line_bbox=(10, 220, 400, 260),
            value_bbox=(300, 225, 395, 255),
            det_confidence=0.95,
        )
        pred = TradePrediction(
            outgoing=TradeSidePrediction(items=[item], robux=robux),
            incoming=TradeSidePrediction(),
            detections=[],
            split_y=400.0,
            split_method="header_incoming",
            image_size=(1000, 800),
            model_version="2.0.0",
            provider="CUDAExecutionProvider",
            latency=LatencyBreakdown(0.5, 2.0, 0.1, 1.0, 0.0, 0.1, 3.7),
        )
        self.assertEqual(item.best.id, 101)
        self.assertEqual(item.id, 101)
        self.assertEqual(item.name, "Domino Crown")
        self.assertAlmostEqual(item.confidence, 0.97)
        self.assertEqual(pred.outgoing.item_count, 1)
        self.assertEqual(pred.outgoing.robux_value, 12500)
        self.assertEqual(pred.incoming.item_count, 0)
        self.assertEqual(pred.incoming.robux_value, 0)

        legacy = pred.to_legacy_dict()
        self.assertEqual(
            legacy,
            {
                "outgoing": {
                    "item_count": 1,
                    "robux_value": 12500,
                    "items": [{"id": 101, "name": "Domino Crown"}],
                },
                "incoming": {"item_count": 0, "robux_value": 0, "items": []},
            },
        )
        dumped = json.dumps(pred.to_dict())
        self.assertIn("Domino Crown", dumped)


class TestSpatialResolver(unittest.TestCase):
    def setUp(self):
        self.resolver = SpatialResolver()

    def test_incoming_header_single_item_trade(self):
        dets = [
            _det(5, "outgoing_header", 20, 50, 200, 80),
            _det(0, "item_card", 20, 100, 160, 280),
            _det(6, "incoming_header", 20, 320, 200, 350),
            _det(0, "item_card", 20, 370, 160, 550),
        ]
        layout = self.resolver.resolve(dets, image_size=(800, 600))
        self.assertEqual(layout.split_method, "header_incoming")
        self.assertEqual(layout.split_y, 320.0)
        self.assertEqual(len(layout.outgoing_cards), 1)
        self.assertEqual(len(layout.incoming_cards), 1)

    def test_outgoing_header_only_one_sided(self):
        dets = [
            _det(5, "outgoing_header", 20, 50, 200, 80),
            _det(0, "item_card", 20, 100, 160, 300),
            _det(3, "robux_line", 20, 310, 400, 350),
            _det(4, "robux_value", 320, 315, 390, 345),
        ]
        layout = self.resolver.resolve(dets, image_size=(800, 800))
        self.assertEqual(layout.split_method, "header_outgoing")
        self.assertEqual(len(layout.outgoing_cards), 1)
        self.assertEqual(len(layout.incoming_cards), 0)
        self.assertIsNotNone(layout.outgoing_robux)
        self.assertIsNone(layout.incoming_robux)

    def test_1to1_child_assignment_and_robux_dedup(self):
        dets = [
            _det(6, "incoming_header", 20, 350, 200, 380),
            _det(0, "item_card", 20, 100, 160, 300, conf=0.95),
            _det(0, "item_card", 140, 100, 280, 300, conf=0.90),
            _det(1, "item_thumb", 30, 110, 150, 230, conf=0.96),
            _det(3, "robux_line", 20, 305, 400, 340, conf=0.92),
            _det(4, "robux_value", 330, 310, 390, 335, conf=0.95),
            _det(3, "robux_line", 22, 307, 402, 342, conf=0.60),
        ]
        layout = self.resolver.resolve(dets, image_size=(800, 700))
        self.assertEqual(len(layout.outgoing_cards), 2)
        self.assertIsNotNone(layout.outgoing_cards[0].thumb)
        self.assertIsNone(layout.outgoing_cards[1].thumb)
        self.assertIsNotNone(layout.outgoing_robux)
        self.assertAlmostEqual(layout.outgoing_robux.line.confidence, 0.92)

    def test_scale_invariant_row_sorting_4k(self):
        dets = [
            _det(6, "incoming_header", 40, 800, 400, 860),
            _det(0, "item_card", 400, 100, 700, 500),
            _det(0, "item_card", 50, 130, 350, 530),
        ]
        layout = self.resolver.resolve(dets, image_size=(3840, 2160))
        self.assertEqual(len(layout.outgoing_cards), 2)
        self.assertEqual(layout.outgoing_cards[0].card.bbox_xyxy[0], 50)
        self.assertEqual(layout.outgoing_cards[1].card.bbox_xyxy[0], 400)


class TestOCRGuards(unittest.TestCase):
    def test_parse_robux_and_zero_width_prepare_guard(self):
        self.assertEqual(ONNXTextRecognizer.parse_robux_int("Robux"), 0)
        self.assertEqual(ONNXTextRecognizer.parse_robux_int("10,500"), 10500)
        self.assertEqual(ONNXTextRecognizer.parse_robux_int(""), 0)

        rec = ONNXTextRecognizer.__new__(ONNXTextRecognizer)
        skinny = np.zeros((150, 1, 3), dtype=np.uint8)
        prepped = rec._prepare_strip(skinny)
        self.assertEqual(prepped.shape[0], 48)
        self.assertGreaterEqual(prepped.shape[1], 16)


class TestMetrics(unittest.TestCase):
    def test_calibration_ocr_and_map(self):
        self.assertAlmostEqual(evaluate.compute_cer(["abc"], ["adc"]), 1 / 3)
        self.assertAlmostEqual(evaluate.compute_wer(["hello world"], ["hello earth"]), 0.5)
        self.assertAlmostEqual(evaluate.compute_ece([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(evaluate.compute_brier([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(evaluate.compute_auroc([0.9, 0.8, 0.2], [1, 1, 0]), 1.0)
        # Verify ties handling: pos=[0.5, 0.8], neg=[0.5, 0.2] -> wins = (1 + 0.5) + (1 + 1) = 3.5 / 4 = 0.875
        self.assertAlmostEqual(evaluate.compute_auroc([0.5, 0.8, 0.5, 0.2], [1, 1, 0, 0]), 0.875)

        preds = [[_det(0, "item_card", 10, 10, 110, 110, conf=0.9)]]
        gts = [[{"class_id": 0, "bbox_xyxy": [10, 10, 110, 110]}]]
        map_res = evaluate.compute_coco_map(preds, gts)
        self.assertAlmostEqual(map_res["mAP50"], 1.0)
        self.assertAlmostEqual(map_res["mAP50_95"], 1.0)

    def test_missed_detections_excluded_from_calibration(self):
        cand_ok = ItemCandidate(101, "Domino Crown", 0.90, 0.90, 0.85, None)
        pred_item = ItemPrediction(
            top_k=[cand_ok],
            det_confidence=0.95,
            card_bbox=(10, 10, 110, 210),
            thumb_bbox=(15, 15, 105, 105),
            name_bbox=None,
            visual_margin=0.90,
            ocr_triggered=False,
            ocr_raw_text=None,
            ocr_confidence=None,
            decision_source="visual_fastpath",
        )
        pred_miss_one = TradePrediction(
            outgoing=TradeSidePrediction(items=[pred_item]),
            incoming=TradeSidePrediction(),
            detections=[],
            split_y=300.0,
            split_method="single_side",
            image_size=(800, 600),
            model_version="2.0.0",
            provider="CPUExecutionProvider",
            latency=LatencyBreakdown(1.0, 2.0, 0.1, 1.0, 0.0, 0.1, 4.2),
        )
        rec = {
            "outgoing": {
                "robux_value": 0,
                "items": [
                    {"id": 101, "name": "Domino Crown", "bbox_xyxy": [10, 10, 110, 210]},
                    {"id": 102, "name": "Clockwork Shades", "bbox_xyxy": [200, 10, 300, 210]},
                ],
            },
            "incoming": {"robux_value": 0, "items": []},
        }
        report = evaluate.evaluate_predictions([rec], [pred_miss_one])
        self.assertEqual(report["classification"]["num_items"], 2)
        self.assertEqual(report["classification"]["num_matched_items"], 1)
        self.assertEqual(report["classification"]["missed_detections"], 1)
        self.assertAlmostEqual(report["classification"]["top1_accuracy"], 0.5)
        self.assertAlmostEqual(report["classification"]["top1_matched_accuracy"], 1.0)
        # ECE is computed strictly on matched item (conf=0.90, correct=1 -> |1.0 - 0.90| = 0.10)
        self.assertEqual(report["calibration"]["num_samples"], 1)
        self.assertAlmostEqual(report["calibration"]["ece_15"], 0.10)
        self.assertIsNone(report["calibration"]["auroc"])


if __name__ == "__main__":
    unittest.main()
