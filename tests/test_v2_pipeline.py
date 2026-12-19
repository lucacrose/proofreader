import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from proofreader.assets import AssetManager, compute_sha256, verify_sha256
from proofreader.engine import TradeEngine
from proofreader.pipeline.detector import ONNXDetector, _letterbox
from proofreader.pipeline.embedder import VisualEmbedder
from proofreader.pipeline.fusion import FusionConfig, MultimodalFusion, VisualMatchResult
from proofreader.pipeline.ocr import OCRTextResult, ONNXTextRecognizer, _load_vocab, _split_multiline_crop
from proofreader.runtime.backend import RuntimeBackend, _check_conflicting_ort_installs
from proofreader.schema import Detection


class _FakeDist:
    def __init__(self, name: str):
        self.metadata = {"Name": name}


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

    def test_conflicting_ort_distributions_warning(self):
        with patch(
            "proofreader.runtime.backend.importlib_metadata.distributions",
            return_value=[_FakeDist("onnxruntime"), _FakeDist("onnxruntime-gpu")],
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                found = _check_conflicting_ort_installs()
                self.assertEqual(found, ["onnxruntime", "onnxruntime-gpu"])
                self.assertTrue(any("Conflicting" in str(w.message) or "conflicting" in str(w.message) for w in caught))

        with patch(
            "proofreader.runtime.backend.importlib_metadata.distributions",
            return_value=[_FakeDist("onnxruntime-gpu")],
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                found = _check_conflicting_ort_installs()
                self.assertEqual(found, ["onnxruntime-gpu"])
                self.assertEqual(len(caught), 0)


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
        expected_geom = (0.35 * 0.35 * 0.65 * 0.80) ** 0.25
        self.assertAlmostEqual(res.confidence, expected_geom, places=4)

        # Garbage letter-heavy crop forced through masked Robux decoding must stay low-confidence
        garbage_probs = np.array(
            [
                [0.01, 0.02, 0.01, 0.01, 0.90, 0.03, 0.01, 0.01],  # 'A'=0.90, '0'=0.02
                [0.01, 0.01, 0.03, 0.01, 0.02, 0.90, 0.01, 0.01],  # 'B'=0.90, '1'=0.03
            ],
            dtype=np.float32,
        )
        garbage_res = rec._decode_ctc(garbage_probs, masked_robux=True)
        self.assertLess(garbage_res.confidence, 0.15)

    def test_load_vocab_and_constant_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            p_no_space = tpath / "vocab1.txt"
            p_no_space.write_text("0\n1\na\n", encoding="utf-8")
            self.assertEqual(_load_vocab(p_no_space), ["<blank>", "0", "1", "a", " "])

            p_with_space = tpath / "vocab2.txt"
            p_with_space.write_text("0\n1\n \n", encoding="utf-8")
            self.assertEqual(_load_vocab(p_with_space), ["<blank>", "0", "1", " "])
            self.assertEqual(_load_vocab(p_with_space, vocab_dim=5), ["<blank>", "0", "1", " ", " "])

        # Verify constant median padding prevents smearing a dark rightmost stroke across padded columns
        captured_tensors = []

        class _FakeMeta:
            def __init__(self, name, shape, typ):
                self.name = name
                self.shape = shape
                self.type = typ

        class _FakeSession:
            def get_inputs(self):
                return [_FakeMeta("x", ["b", 3, 48, "w"], "tensor(float)")]

            def get_outputs(self):
                return [_FakeMeta("y", ["b", 10, 8], "tensor(float)")]

            def run(self, _, feed):
                t = next(iter(feed.values()))
                captured_tensors.append(t.copy())
                out = np.zeros((t.shape[0], 10, 8), dtype=np.float32)
                out[:, :, 0] = 1.0
                return [out]

        rec = ONNXTextRecognizer.__new__(ONNXTextRecognizer)
        rec.session = _FakeSession()
        rec.input_name = "x"
        rec.input_dtype = np.float32
        rec.vocab = ["<blank>", "0", "1", "2", "A", "B", "O", " "]
        rec.width_bucket_step = 32

        # Bright background with a dark glyph stroke only on rows 14..34 of the rightmost column
        strip = np.full((48, 30, 3), 240, dtype=np.uint8)
        strip[14:34, -1:, :] = 10
        rec._prepare_strip = lambda s: s
        # Pad from width 30 -> 32; median over last 2 columns stays background white (240) instead of smearing 10
        rec._run_bucketed_inference([strip])
        self.assertEqual(len(captured_tensors), 1)
        self.assertGreater(float(captured_tensors[0][0, 0, 24, 31]), 0.5)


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

    def test_ocr_fuzzy_backfill_for_visual_candidates(self):
        # Catalog > 10 items sharing prefix so item 215 stays outside ocr_top_k(limit=10)
        db = [{"id": 200 + i, "name": f"Golden Crown {chr(65 + i)}"} for i in range(15)]
        db.append({"id": 215, "name": "Golden Crown"})
        fusion = MultimodalFusion(
            item_db=db,
            id_to_index={it["id"]: idx for idx, it in enumerate(db)},
            config=FusionConfig(),
        )
        full_probs = np.full(len(db), 0.01, dtype=np.float32)
        full_cos = np.full(len(db), 0.25, dtype=np.float32)
        full_probs[15] = 0.60
        full_cos[15] = 0.62
        vis = VisualMatchResult(
            top_k_ids=[215, 200, 201],
            top_k_probs=[0.60, 0.05, 0.05],
            top_k_cosines=[0.62, 0.30, 0.30],
            visual_margin=0.55,
            full_probs=full_probs,
            full_cosines=full_cos,
        )
        pred = fusion.fuse_item(
            det_confidence=0.90,
            card_bbox=(0, 0, 100, 200),
            thumb_bbox=(5, 5, 95, 95),
            name_bbox=(5, 100, 95, 130),
            visual=vis,
            ocr_raw_text="Golden Crown Z",
            ocr_confidence=0.90,
            ocr_triggered=True,
            top_k=3,
        )
        cand_215 = next(c for c in pred.top_k if c.id == 215)
        self.assertIsNotNone(cand_215.ocr_score)
        self.assertGreater(cand_215.ocr_score, 0.7)

    def test_in_dist_low_prob_vs_true_ood(self):
        # (a) Low-prob in-distribution visual+OCR match should NOT become "unresolved"
        vis_in = VisualMatchResult(
            top_k_ids=[101, 102, 103],
            top_k_probs=[1e-4, 5e-5, 1e-5],
            top_k_cosines=[0.45, 0.35, 0.20],
            visual_margin=5e-5,
        )
        pred_in = self.fusion.fuse_item(
            det_confidence=0.85,
            card_bbox=(0, 0, 100, 200),
            thumb_bbox=(5, 5, 95, 95),
            name_bbox=(5, 100, 95, 130),
            visual=vis_in,
            ocr_raw_text="Domino Crown",
            ocr_confidence=0.80,
            ocr_triggered=True,
            top_k=3,
        )
        self.assertEqual(pred_in.decision_source, "multimodal_fusion")
        self.assertEqual(pred_in.id, 101)
        self.assertGreater(pred_in.confidence, 0.50)

        # (b) True OOD (weak cosine < 0.35 and weak OCR < 0.50) -> "unresolved" with capped confidence
        vis_ood = VisualMatchResult(
            top_k_ids=[101, 102, 103],
            top_k_probs=[0.40, 0.35, 0.25],
            top_k_cosines=[0.18, 0.15, 0.10],
            visual_margin=0.05,
        )
        pred_ood = self.fusion.fuse_item(
            det_confidence=0.80,
            card_bbox=(0, 0, 100, 200),
            thumb_bbox=(5, 5, 95, 95),
            name_bbox=(5, 100, 95, 130),
            visual=vis_ood,
            ocr_raw_text="qqqqq",
            ocr_confidence=0.40,
            ocr_triggered=True,
            top_k=3,
        )
        self.assertEqual(pred_ood.decision_source, "unresolved")
        self.assertLess(pred_ood.confidence, 0.55)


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


class TestSubcenterEmbedderAndBatchEngine(unittest.TestCase):
    def test_2d_and_3d_subcenter_prototypes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            emb_vec = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

            p2d = tdir / "proto_2d.npz"
            np.savez(
                p2d,
                embeddings=emb_vec.astype(np.float16),
                item_ids=np.array([10, 20], dtype=np.int64),
                logit_scale=np.array(30.0, dtype=np.float32),
                temperature=np.array(1.0, dtype=np.float32),
                input_size=np.array(224, dtype=np.int64),
                mean=np.array([0.485, 0.456, 0.406], dtype=np.float32),
                std=np.array([0.229, 0.224, 0.225], dtype=np.float32),
            )

            # 3D (2 classes, 2 subcenters each, dim 2)
            sub_embs = np.array(
                [
                    [[1.0, 0.0], [0.0, 0.2]],  # class 10: sub0=(1,0), sub1=(0,1) normalized
                    [[0.0, -1.0], [0.6, 0.8]],  # class 20: sub1=(0.6, 0.8)
                ],
                dtype=np.float16,
            )
            p3d = tdir / "proto_3d.npz"
            np.savez(
                p3d,
                embeddings=sub_embs,
                item_ids=np.array([10, 20], dtype=np.int64),
                logit_scale=np.array(30.0, dtype=np.float32),
                temperature=np.array(1.0, dtype=np.float32),
                input_size=np.array(224, dtype=np.int64),
                mean=np.array([0.485, 0.456, 0.406], dtype=np.float32),
                std=np.array([0.229, 0.224, 0.225], dtype=np.float32),
            )

            class _MockInp:
                name = "images"
                type = "tensor(float)"

            class _MockSess:
                def get_inputs(self):
                    return [_MockInp()]

                def run(self, _, feed):
                    b = next(iter(feed.values())).shape[0]
                    # Batch 0 aligns with (1, 0), Batch 1 aligns with (0.6, 0.8)
                    out = np.array([[1.0, 0.0], [0.6, 0.8]], dtype=np.float32)[:b]
                    return [out]

            fake_backend = MagicMock()
            fake_backend.create_session.return_value = (_MockSess(), "CPUExecutionProvider")

            dummy_onnx = tdir / "emb.onnx"
            dummy_onnx.write_bytes(b"mock")
            crops = [np.zeros((32, 32, 3), dtype=np.uint8), np.zeros((32, 32, 3), dtype=np.uint8)]

            ve2 = VisualEmbedder(dummy_onnx, p2d, fake_backend)
            self.assertEqual(ve2.num_subcenters, 1)
            res2 = ve2.match_crops(crops, top_k=2, return_full=True)
            self.assertEqual(res2[0].top_k_ids[0], 10)
            self.assertAlmostEqual(float(res2[0].full_cosines[0]), 1.0, places=3)

            ve3 = VisualEmbedder(dummy_onnx, p3d, fake_backend)
            self.assertEqual(ve3.num_subcenters, 2)
            res3 = ve3.match_crops(crops, top_k=2, return_full=True)
            self.assertEqual(res3[0].top_k_ids[0], 10)
            self.assertEqual(res3[1].top_k_ids[0], 20)
            self.assertAlmostEqual(float(res3[1].full_cosines[1]), 1.0, places=3)

    def test_fp16_cpu_fallback_switches_to_int8(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp)
            names = [
                "detector_fp16.onnx",
                "embedder_fp16.onnx",
                "ocr_rec_fp16.onnx",
                "detector_int8.onnx",
                "embedder_int8.onnx",
                "ocr_rec_fp32.onnx",
                "prototypes.npz",
                "fusion_config.json",
                "ocr_vocab.txt",
                "item_database.json",
            ]
            entries = {}
            for n in names:
                p = bdir / n
                if n == "item_database.json":
                    p.write_text(json.dumps([{"id": 101, "name": "Domino Crown"}]), encoding="utf-8")
                elif n == "fusion_config.json":
                    p.write_text(json.dumps({"weights": [1.0, 2.5, 4.5]}), encoding="utf-8")
                elif n == "ocr_vocab.txt":
                    p.write_text("0\n1\n", encoding="utf-8")
                elif n == "prototypes.npz":
                    np.savez(
                        p,
                        embeddings=np.ones((1, 2, 4), dtype=np.float16),
                        item_ids=np.array([101], dtype=np.int64),
                        input_size=np.array(224, dtype=np.int64),
                    )
                else:
                    p.write_bytes(b"payload-" + n.encode("utf-8"))
                entries[n] = {"filename": n, "size": p.stat().st_size, "sha256": compute_sha256(p)}

            manifest = {
                "version": "2.0.0",
                "shared": {k: entries[k] for k in ("prototypes.npz", "fusion_config.json", "ocr_vocab.txt", "item_database.json")},
                "bundles": {
                    "fp16": {"detector": entries["detector_fp16.onnx"], "embedder": entries["embedder_fp16.onnx"], "ocr_rec": entries["ocr_rec_fp16.onnx"]},
                    "int8": {"detector": entries["detector_int8.onnx"], "embedder": entries["embedder_int8.onnx"], "ocr_rec": entries["ocr_rec_fp32.onnx"]},
                },
            }
            (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            fake_det_fp16 = MagicMock(provider="CPUExecutionProvider")
            fake_det_int8 = MagicMock(provider="CPUExecutionProvider")
            det_calls = []

            def _det_factory(path, backend):
                det_calls.append(Path(path).name)
                return fake_det_fp16 if "fp16" in str(path) else fake_det_int8

            fake_gpu_backend = MagicMock()
            fake_gpu_backend.precision = "auto"
            fake_gpu_backend.selection = MagicMock(provider="CUDAExecutionProvider", bundle_precision="fp16")
            fake_cpu_backend = MagicMock()
            fake_cpu_backend.precision = "int8"
            fake_cpu_backend.selection = MagicMock(provider="CPUExecutionProvider", bundle_precision="int8")

            with patch("proofreader.engine.RuntimeBackend", side_effect=[fake_gpu_backend, fake_cpu_backend]), \
                 patch("proofreader.engine.ONNXDetector", side_effect=_det_factory), \
                 patch("proofreader.engine.VisualEmbedder", return_value=MagicMock(provider="CPUExecutionProvider", id_to_index={101: 0})), \
                 patch("proofreader.engine.ONNXTextRecognizer", return_value=MagicMock(provider="CPUExecutionProvider")):
                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("always")
                    eng = TradeEngine(device="auto", precision="auto", bundle_dir=bdir)

            self.assertEqual(eng.assets.precision, "int8")
            self.assertEqual(det_calls, ["detector_fp16.onnx", "detector_int8.onnx"])
            self.assertEqual(eng.provider, "CPUExecutionProvider")

    def test_analyze_batch_invokes_each_stage_once(self):
        from proofreader.pipeline.resolver import SpatialResolver

        eng = TradeEngine.__new__(TradeEngine)
        eng.default_top_k = 3
        eng.model_version = "2.0.0"
        eng.provider = "CUDAExecutionProvider"
        eng.resolver = SpatialResolver()
        eng.fusion = MultimodalFusion(
            item_db=[{"id": 101, "name": "Domino Crown"}],
            id_to_index={101: 0},
            config=FusionConfig(),
        )

        # Each image has 1 card failing fastpath + 1 robux box
        def _fake_dets(*args, **kwargs):
            n = len(args[0])
            det = [
                Detection(0, "item_card", 0.95, (10, 50, 150, 250), (0.01, 0.08, 0.2, 0.4)),
                Detection(1, "item_thumb", 0.95, (20, 60, 140, 180), (0.02, 0.1, 0.18, 0.3)),
                Detection(2, "item_name", 0.90, (20, 185, 140, 230), (0.02, 0.3, 0.18, 0.38)),
                Detection(3, "robux_line", 0.90, (10, 260, 200, 300), (0.01, 0.43, 0.25, 0.5)),
                Detection(4, "robux_value", 0.90, (120, 265, 190, 295), (0.15, 0.44, 0.24, 0.49)),
            ]
            return [list(det) for _ in range(n)]

        eng.detector = MagicMock()
        eng.detector.detect_batch.side_effect = _fake_dets

        eng.embedder = MagicMock()
        eng.embedder.match_crops.side_effect = lambda crops, **kw: [
            VisualMatchResult([101], [0.55], [0.52], 0.50) for _ in crops
        ]

        eng.ocr = MagicMock()
        eng.ocr.recognize_batch.side_effect = lambda names, robux: (
            [OCRTextResult("Domino Crown", 0.95, [0.95] * 12) for _ in names],
            [OCRTextResult("1,250", 0.98, [0.98] * 5) for _ in robux],
        )
        eng.ocr.parse_robux_int = ONNXTextRecognizer.parse_robux_int

        imgs = [np.zeros((600, 800, 3), dtype=np.uint8) for _ in range(3)]
        for im in imgs:
            im[80:140, 40:110] = 200  # non-blank mock thumbnail texture
        preds = eng.analyze_batch(imgs, conf_threshold=0.25, top_k=3)

        self.assertEqual(len(preds), 3)
        self.assertEqual(eng.detector.detect_batch.call_count, 1)
        self.assertEqual(eng.embedder.match_crops.call_count, 1)
        self.assertEqual(eng.ocr.recognize_batch.call_count, 1)
        self.assertEqual(len(eng.embedder.match_crops.call_args[0][0]), 3)
        self.assertEqual(len(eng.ocr.recognize_batch.call_args[0][0]), 3)
        self.assertEqual(len(eng.ocr.recognize_batch.call_args[0][1]), 3)
        for p in preds:
            self.assertEqual(p.outgoing.item_count, 1)
            self.assertEqual(p.outgoing.items[0].id, 101)
            self.assertEqual(p.outgoing.robux_value, 1250)

    def test_partial_gpu_fallback_reloads_only_fallback_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp)
            names = [
                "detector_fp16.onnx",
                "embedder_fp16.onnx",
                "ocr_rec_fp16.onnx",
                "detector_int8.onnx",
                "embedder_int8.onnx",
                "ocr_rec_fp32.onnx",
                "prototypes.npz",
                "fusion_config.json",
                "ocr_vocab.txt",
                "item_database.json",
            ]
            entries = {}
            for n in names:
                p = bdir / n
                if n == "item_database.json":
                    p.write_text(json.dumps([{"id": 101, "name": "Domino Crown"}]), encoding="utf-8")
                elif n == "fusion_config.json":
                    p.write_text(json.dumps({"weights": [1.0, 2.5, 4.5]}), encoding="utf-8")
                elif n == "ocr_vocab.txt":
                    p.write_text("0\n1\n", encoding="utf-8")
                elif n == "prototypes.npz":
                    np.savez(
                        p,
                        embeddings=np.ones((1, 2, 4), dtype=np.float16),
                        item_ids=np.array([101], dtype=np.int64),
                        input_size=np.array(224, dtype=np.int64),
                    )
                else:
                    p.write_bytes(b"payload-" + n.encode("utf-8"))
                entries[n] = {"filename": n, "size": p.stat().st_size, "sha256": compute_sha256(p)}

            manifest = {
                "version": "2.0.0",
                "shared": {k: entries[k] for k in ("prototypes.npz", "fusion_config.json", "ocr_vocab.txt", "item_database.json")},
                "bundles": {
                    "fp16": {"detector": entries["detector_fp16.onnx"], "embedder": entries["embedder_fp16.onnx"], "ocr_rec": entries["ocr_rec_fp16.onnx"]},
                    "int8": {"detector": entries["detector_int8.onnx"], "embedder": entries["embedder_int8.onnx"], "ocr_rec": entries["ocr_rec_fp32.onnx"]},
                },
            }
            (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            ocr_calls = []

            def _ocr_factory(path, vocab, backend, **kw):
                ocr_calls.append(Path(path).name)
                prov = "TensorrtExecutionProvider" if "fp16" in str(path) else "CPUExecutionProvider"
                return MagicMock(provider=prov if "fp32" in str(path) else "CPUExecutionProvider")

            fake_gpu_backend = MagicMock(precision="auto")
            fake_gpu_backend.selection = MagicMock(provider="TensorrtExecutionProvider", bundle_precision="fp16")
            fake_cpu_backend = MagicMock(precision="int8")
            fake_cpu_backend.selection = MagicMock(provider="CPUExecutionProvider", bundle_precision="int8")

            with patch("proofreader.engine.RuntimeBackend", side_effect=[fake_gpu_backend, fake_cpu_backend]), \
                 patch("proofreader.engine.ONNXDetector", return_value=MagicMock(provider="TensorrtExecutionProvider")), \
                 patch("proofreader.engine.VisualEmbedder", return_value=MagicMock(provider="TensorrtExecutionProvider", id_to_index={101: 0})), \
                 patch("proofreader.engine.ONNXTextRecognizer", side_effect=_ocr_factory):
                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("always")
                    eng = TradeEngine(device="auto", precision="auto", bundle_dir=bdir)

            self.assertEqual(ocr_calls, ["ocr_rec_fp16.onnx", "ocr_rec_fp32.onnx"])
            self.assertEqual(eng.providers["detector"], "TensorrtExecutionProvider")
            self.assertEqual(eng.providers["ocr"], "CPUExecutionProvider")

    def test_nhwc_uint8_preprocessing_and_cuda_fixed_shapes(self):
        from types import SimpleNamespace

        # Detector NHWC uint8 + CUDA B=1 sequential batching
        seen_det_shapes = []

        class _DetSess:
            def get_inputs(self):
                return [SimpleNamespace(name="images", type="tensor(uint8)", shape=["batch", 640, 640, 3])]

            def get_outputs(self):
                return [SimpleNamespace(name="output0")]

            def run(self, _out, feed):
                arr = feed["images"]
                seen_det_shapes.append((arr.shape, arr.dtype))
                return [np.zeros((arr.shape[0], 300, 6), dtype=np.float32)]

        det_backend = MagicMock()
        det_backend.create_session.return_value = (_DetSess(), "CUDAExecutionProvider")
        det = ONNXDetector(Path("dummy.onnx"), det_backend)
        det._runner.use_iobinding = False
        self.assertTrue(det.is_nhwc_uint8)
        det.detect_batch([np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)])
        self.assertEqual(seen_det_shapes, [((1, 640, 640, 3), np.uint8)] * 3)

        # Embedder NHWC uint8 + CUDA fixed B=8 padding
        seen_emb_shapes = []

        class _EmbSess:
            def get_inputs(self):
                return [SimpleNamespace(name="images", type="tensor(uint8)", shape=["batch", 160, 160, 3])]

            def get_outputs(self):
                return [SimpleNamespace(name="embeddings")]

            def run(self, _out, feed):
                arr = feed["images"]
                seen_emb_shapes.append((arr.shape, arr.dtype))
                return [np.ones((arr.shape[0], 4), dtype=np.float32)]

        with tempfile.TemporaryDirectory() as tmp:
            proto = Path(tmp) / "proto.npz"
            np.savez(
                proto,
                embeddings=np.ones((1, 2, 4), dtype=np.float32),
                item_ids=np.array([101], dtype=np.int64),
                input_size=np.array(160, dtype=np.int64),
            )
            emb_backend = MagicMock()
            emb_backend.create_session.return_value = (_EmbSess(), "CUDAExecutionProvider")
            emb = VisualEmbedder(Path("dummy.onnx"), proto, emb_backend)
            emb._runner.use_iobinding = False
            self.assertTrue(emb.is_nhwc_uint8)
            out_embs = emb.encode_crops([np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(3)])
            self.assertEqual(out_embs.shape, (3, 4))
            self.assertEqual(seen_emb_shapes, [((8, 160, 160, 3), np.uint8)])

        # OCR NHWC uint8 + CUDA fixed (B=8, W=320) padding
        seen_ocr_shapes = []

        class _OcrSess:
            def get_inputs(self):
                return [SimpleNamespace(name="x", type="tensor(uint8)", shape=["batch", 48, "width", 3])]

            def get_outputs(self):
                return [SimpleNamespace(name="out", shape=["batch", "time", 4])]

            def run(self, _out, feed):
                arr = feed["x"]
                seen_ocr_shapes.append((arr.shape, arr.dtype))
                probs = np.zeros((arr.shape[0], 20, 4), dtype=np.float32)
                probs[:, :, 0] = 1.0
                return [probs]

        with tempfile.TemporaryDirectory() as tmp:
            vocab = Path(tmp) / "vocab.txt"
            vocab.write_text("0\n1\n", encoding="utf-8")
            ocr_backend = MagicMock()
            ocr_backend.create_session.return_value = (_OcrSess(), "CUDAExecutionProvider")
            ocr = ONNXTextRecognizer(Path("dummy.onnx"), vocab, ocr_backend)
            ocr._runner.use_iobinding = False
            self.assertTrue(ocr.is_nhwc_uint8)
            ocr._run_bucketed_inference([np.zeros((32, 90, 3), dtype=np.uint8), np.zeros((32, 170, 3), dtype=np.uint8)])
            self.assertEqual(seen_ocr_shapes, [((8, 48, 320, 3), np.uint8)])

    def test_openvino_and_xnnpack_aliases(self):
        with patch(
            "proofreader.runtime.backend.ort.get_available_providers",
            return_value=["OpenVINOExecutionProvider", "XNNPACKExecutionProvider", "CPUExecutionProvider"],
        ):
            ov = RuntimeBackend(device="openvino")
            self.assertEqual(ov.selection.provider, "OpenVINOExecutionProvider")
            self.assertEqual(ov.selection.bundle_precision, "int8")

            xn = RuntimeBackend(device="xnnpack")
            self.assertEqual(xn.selection.provider, "XNNPACKExecutionProvider")
            self.assertEqual(xn.selection.bundle_precision, "int8")

    def test_fold_uint8_nhwc_and_freeze_spatial_dims(self):
        import onnx
        from onnx import TensorProto, helper
        from proofreader.train.export_onnx import freeze_detector_spatial_dims, fold_uint8_nhwc_preproc

        x = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, "height", "width"])
        y = helper.make_tensor_value_info("out", TensorProto.FLOAT, ["batch", 3, 64, 64])
        node = helper.make_node("Identity", ["images"], ["out"], name="id_0")
        graph = helper.make_graph([node], "test_g", [x], [y])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        freeze_detector_spatial_dims(model, height=64, width=64)
        folded = fold_uint8_nhwc_preproc(model, mean_rgb=(0.0, 0.0, 0.0), std_rgb=(1.0, 1.0, 1.0), bgr_to_rgb=True)
        inp = folded.graph.input[0]
        dims = [d.dim_param or d.dim_value for d in inp.type.tensor_type.shape.dim]
        self.assertEqual(inp.type.tensor_type.elem_type, TensorProto.UINT8)
        self.assertEqual(dims, ["batch", 64, 64, 3])
        onnx.checker.check_model(folded)

    def test_robux_grammar_beam_search_and_topk(self):
        rec = ONNXTextRecognizer.__new__(ONNXTextRecognizer)
        rec.vocab = ["<blank>", "0", "1", "2", "3", "5", "7", ","]
        rec.robux_allowed_mask = np.array([True] * len(rec.vocab))
        rec.use_beam_search = True

        # Ambiguous Robux sequence "1,370" vs missing '7' ("1,30" invalid grammar -> must find '7'!)
        # Timesteps: '1', ',', '3', ('7' vs <blank> slightly higher), '0'
        probs = np.array(
            [
                [0.02, 0.01, 0.90, 0.02, 0.01, 0.01, 0.01, 0.02],  # '1'
                [0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.92],  # ','
                [0.02, 0.01, 0.01, 0.01, 0.90, 0.01, 0.02, 0.02],  # '3'
                [0.45, 0.01, 0.01, 0.01, 0.01, 0.15, 0.35, 0.01],  # <blank>=0.45 beats '7'=0.35 on greedy!
                [0.02, 0.90, 0.01, 0.01, 0.01, 0.01, 0.02, 0.02],  # '0'
            ],
            dtype=np.float32,
        )
        res = rec._decode_ctc(probs, masked_robux=True)
        # Grammar rejects "1,30" (2 digits after comma) and rescues "1,370" + top-k "1,350"
        self.assertEqual(res.text, "1,370")
        self.assertGreaterEqual(len(res.hypotheses), 2)
        self.assertEqual(res.hypotheses[1][0], "1,350")

        # Reject invalid leading comma / short comma group (",250" -> "250")
        bad_comma = np.array(
            [
                [0.25, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.69],  # ',' at start (invalid)
                [0.02, 0.01, 0.01, 0.90, 0.02, 0.01, 0.01, 0.02],  # '2'
                [0.02, 0.01, 0.01, 0.01, 0.01, 0.92, 0.01, 0.02],  # '5'
                [0.02, 0.90, 0.01, 0.01, 0.01, 0.01, 0.02, 0.02],  # '0'
            ],
            dtype=np.float32,
        )
        clean_res = rec._decode_ctc(bad_comma, masked_robux=True)
        self.assertEqual(clean_res.text, "250")

    def test_catalog_trie_ctc_beam_search(self):
        rec = ONNXTextRecognizer.__new__(ONNXTextRecognizer)
        rec.vocab = ["<blank>", "D", "o", "a", "m", "i", "n", "C", "r", "w", "x", " "]
        rec.use_beam_search = True
        rec.set_item_names(["Domino Crown", "Valkyrie Helm"])

        # Ambiguous second letter ('a'=0.48 vs 'o'=0.47): greedy reads "Damino Crown", Trie rescues "Domino Crown"
        seq = ["D", ("a", 0.48, "o", 0.47), "m", "i", "n", "o", " ", "C", "r", "o", "w", "n"]
        probs = np.full((len(seq), len(rec.vocab)), 1e-4, dtype=np.float32)
        for t, item in enumerate(seq):
            if isinstance(item, tuple):
                c1, p1, c2, p2 = item
                probs[t, rec.vocab.index(c1)] = p1
                probs[t, rec.vocab.index(c2)] = p2
                probs[t, 0] = max(1e-4, 1.0 - p1 - p2 - 0.01)
            else:
                probs[t, rec.vocab.index(item)] = 0.95
                probs[t, 0] = 0.04
        res = rec._decode_ctc(probs, masked_robux=False)
        self.assertEqual(res.text, "Domino Crown")
        self.assertTrue(any(h[0] == "Domino Crown" for h in res.hypotheses))

    def test_trigram_prefilter_and_truncation_prefix_score(self):
        db = [{"id": 1000 + i, "name": f"Catalog Item Number {i}"} for i in range(150)]
        db.append({"id": 9999, "name": "Gucci Saint Francis Cloak x Achille Lauro (3.0)"})
        fusion = MultimodalFusion(
            item_db=db,
            id_to_index={row["id"]: idx for idx, row in enumerate(db)},
            config=FusionConfig(),
        )
        # Trigram pre-filter + truncation-aware prefix scoring must retrieve full item near 1.0
        matches = fusion.ocr_top_k("Gucci Saint Francis Cloa...", limit=5)
        self.assertGreater(len(matches), 0)
        self.assertEqual(matches[0][0], 9999)
        self.assertGreaterEqual(matches[0][1], 0.92)

    def test_ycrcb_contrast_stretch_preserves_chroma(self):
        from proofreader.pipeline.ocr import _maybe_stretch_contrast

        # Dark gray glyph on crimson red panel: YCrCb stretch must preserve red hue without clipping G to 0
        bgr = np.full((24, 60, 3), (50, 35, 180), dtype=np.uint8)
        bgr[6:18, 15:45] = (45, 45, 48)
        stretched = _maybe_stretch_contrast(bgr)
        # Background pixels must remain cleanly distinct from dark glyph luminance and not lose all G
        bg_px = stretched[2, 2].astype(int)
        fg_px = stretched[12, 30].astype(int)
        self.assertGreater(int(bg_px[2]), int(fg_px[2]) + 40)
        self.assertGreater(int(bg_px[1]), 15)

    def test_domain_ocr_fp16_casts_and_int8_cpu_execution(self):
        import onnx
        import onnxruntime as ort
        from proofreader.train.export_onnx import convert_to_fp16, fold_uint8_nhwc_file
        from proofreader.train.ocr_trainer import RobloxConvSTR, export_ocr_onnx, quantize_ocr_int8

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = RobloxConvSTR(vocab_size=97, dropout=0.0, use_svtr=True).eval()
            fp32 = export_ocr_onnx(model, root / "ocr_fp32.onnx")
            fp32_u8 = fold_uint8_nhwc_file(
                fp32,
                root / "ocr_fp32_u8.onnx",
                mean_rgb=(0.5, 0.5, 0.5),
                std_rgb=(0.5, 0.5, 0.5),
                bgr_to_rgb=True,
                dynamic_hw=True,
            )
            fp16 = convert_to_fp16(fp32_u8, root / "ocr_fp16.onnx")
            int8_nchw = quantize_ocr_int8(fp32, root / "ocr_int8_nchw.onnx", [], max_samples=4)
            int8_u8 = fold_uint8_nhwc_file(
                int8_nchw,
                root / "ocr_int8.onnx",
                mean_rgb=(0.5, 0.5, 0.5),
                std_rgb=(0.5, 0.5, 0.5),
                bgr_to_rgb=True,
                dynamic_hw=True,
            )

            m16 = onnx.load(str(fp16))
            m8 = onnx.load(str(int8_u8))
            fp16_casts = sum(1 for n in m16.graph.node if n.op_type == "Cast")
            int8_casts = sum(1 for n in m8.graph.node if n.op_type == "Cast")
            self.assertLess(fp16_casts, 10)
            self.assertLessEqual(int8_casts, 2)

            sess = ort.InferenceSession(str(int8_u8), providers=["CPUExecutionProvider"])
            x = np.random.randint(0, 255, (2, 48, 128, 3), dtype=np.uint8)
            logits = sess.run(None, {"x": x})[0]
            self.assertEqual(logits.shape, (2, 64, 97))

    def test_c3_spatial_resolver_grid_prior_intra_panel_and_split_guard(self):
        from proofreader.pipeline.resolver import SpatialResolver

        res = SpatialResolver(recover_missing_rois=True)
        dets = [
            Detection(5, "outgoing_header", 0.96, (100, 100, 300, 140), (0.1, 0.1, 0.3, 0.14)),
            # Tall card 1 with both thumb and name
            Detection(0, "item_card", 0.95, (100, 150, 250, 360), (0.1, 0.15, 0.25, 0.36)),
            Detection(1, "item_thumb", 0.95, (105, 152, 245, 290), (0.105, 0.152, 0.245, 0.29)),
            Detection(2, "item_name", 0.92, (110, 295, 240, 340), (0.11, 0.295, 0.24, 0.34)),
            # Tall card 2 missing thumb ROI (e.g., partial occlusion) + soft in-panel conf 0.15
            Detection(0, "item_card", 0.15, (260, 150, 410, 360), (0.26, 0.15, 0.41, 0.36)),
            # Collapsed text-only card (height < 0.85 * width): must recover name ONLY, not fake thumb!
            Detection(0, "item_card", 0.91, (420, 150, 570, 200), (0.42, 0.15, 0.57, 0.20)),
            # Distant outside-panel noise at conf 0.15 -> must be rejected by _admit_intra_panel
            Detection(0, "item_card", 0.15, (1200, 900, 1350, 1100), (0.8, 0.75, 0.9, 0.92)),
            # Trailing single-side robux_line far below cards -> must stay on outgoing side
            Detection(3, "robux_line", 0.96, (100, 560, 600, 610), (0.1, 0.56, 0.6, 0.61)),
            Detection(4, "robux_value", 0.16, (530, 570, 595, 600), (0.53, 0.57, 0.595, 0.6)),
        ]
        admitted = res._admit_intra_panel(dets, anchor_conf=0.25)
        self.assertEqual(sum(1 for d in admitted if d.label == "item_card"), 3)
        self.assertEqual(sum(1 for d in admitted if d.label == "robux_value"), 1)

        layout = res.resolve(admitted, image_size=(1500, 1200))
        self.assertEqual(layout.split_method, "header_outgoing")
        self.assertEqual(len(layout.outgoing_cards), 3)
        self.assertEqual(len(layout.incoming_cards), 0)
        self.assertIsNotNone(layout.outgoing_robux)
        self.assertIsNone(layout.incoming_robux)
        # Card 2 recovered synthetic thumb via sibling prior
        self.assertIsNotNone(layout.outgoing_cards[1].thumb)
        self.assertEqual(layout.outgoing_cards[1].thumb.confidence, 0.0)
        # Collapsed text-only card 3 did NOT get synthetic thumb, and recovered full-card name box
        self.assertIsNone(layout.outgoing_cards[2].thumb)
        self.assertIsNotNone(layout.outgoing_cards[2].name)

    def test_7_feature_multimodal_fusion_and_synthetic_thumb_guard(self):
        db = [
            {"id": 101, "name": "Domino Crown"},
            {"id": 102, "name": "Valkyrie Helm"},
        ]
        cfg = FusionConfig(weights=[1.0, 2.5, 1.2, 4.5, 1.5, 1.5, 0.9], bias=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "fusion_config.json"
            cfg.to_json(cfg_p)
            loaded = FusionConfig.from_json(cfg_p)
            self.assertEqual(len(loaded.weights), 7)

        fusion = MultimodalFusion(item_db=db, id_to_index={101: 0, 102: 1}, config=cfg)
        # Synthetic thumb (thumb_confidence=0.0) must NEVER take visual_fastpath and must not crush strong OCR
        vis = VisualMatchResult(
            top_k_ids=[102, 101],
            top_k_probs=[0.99, 0.0005],
            top_k_cosines=[0.88, 0.15],
            visual_margin=0.9895,
            full_probs=np.array([0.0005, 0.99], dtype=np.float32),
            full_cosines=np.array([0.15, 0.88], dtype=np.float32),
        )
        pred = fusion.fuse_item(
            det_confidence=0.90,
            card_bbox=(0, 0, 100, 140),
            thumb_bbox=(5, 5, 95, 95),
            name_bbox=(5, 98, 95, 130),
            visual=vis,
            ocr_raw_text="Domino...",
            ocr_confidence=0.96,
            ocr_triggered=False,
            top_k=2,
            ocr_hypotheses=[("Domino...", 0.92)],
            thumb_confidence=0.0,
        )
        self.assertNotEqual(pred.decision_source, "visual_fastpath")
        self.assertEqual(pred.id, 101)

    def test_iobinding_session_reuse_and_buffer_immutability(self):
        from types import SimpleNamespace
        from proofreader.runtime import backend as backend_mod
        from proofreader.runtime.backend import IOBindingSession

        class _FakeOrtValue:
            def __init__(self, arr):
                self._arr = arr

            @classmethod
            def ortvalue_from_shape_and_type(cls, shape, dtype, _dev, _id):
                return cls(np.zeros(shape, dtype=dtype))

            @classmethod
            def ortvalue_from_numpy(cls, arr, _dev, _id):
                return cls(arr)

            def update_inplace(self, arr):
                self._arr[...] = arr

            def numpy(self):
                return self._arr.copy()

        class _FakeIOBinding:
            def __init__(self):
                self.in_ov = None
                self.out_ov = None
                self.out_dev = None

            def bind_ortvalue_input(self, _name, ov):
                self.in_ov = ov

            def bind_ortvalue_output(self, _name, ov):
                self.out_ov = ov

            def bind_output(self, _name, dev):
                self.out_dev = dev

            def get_outputs(self):
                return [self.out_ov]

        class _FakeSession:
            def __init__(self):
                self.bind_creates = 0
                self.run_iob_calls = 0

            def get_inputs(self):
                return [SimpleNamespace(name="images", type="tensor(uint8)", shape=["batch", 4, 4, 3])]

            def get_outputs(self):
                return [SimpleNamespace(name="output0", type="tensor(float)", shape=["batch", 2])]

            def io_binding(self):
                self.bind_creates += 1
                return _FakeIOBinding()

            def run_with_iobinding(self, iob):
                self.run_iob_calls += 1
                val = np.sum(iob.in_ov._arr, axis=(1, 2, 3), dtype=np.float32)
                out = np.stack([val, val + 1.0], axis=1)
                if iob.out_ov is not None:
                    iob.out_ov._arr[...] = out
                else:
                    iob.out_ov = _FakeOrtValue(out)

            def run(self, _out, feed):
                arr = next(iter(feed.values()))
                val = np.sum(arr, axis=(1, 2, 3), dtype=np.float32)
                return [np.stack([val, val + 1.0], axis=1)]

        with patch.object(backend_mod.ort, "OrtValue", _FakeOrtValue):
            # 1) TensorRT stays on direct session.run (faster single-image P50 & stream latency)
            sess_trt = _FakeSession()
            runner_trt = IOBindingSession(sess_trt, "TensorrtExecutionProvider")
            self.assertFalse(runner_trt.use_iobinding)
            x1 = np.ones((1, 4, 4, 3), dtype=np.uint8)
            x2 = np.full((1, 4, 4, 3), 2, dtype=np.uint8)
            y_trt = runner_trt.run(x1)
            np.testing.assert_allclose(y_trt, [[48.0, 49.0]])
            self.assertEqual(sess_trt.run_iob_calls, 0)

            # 2) CUDA host-buffer reuse + back-to-back buffer safety & immutability guard
            sess_cuda = _FakeSession()
            runner_cuda = IOBindingSession(sess_cuda, "CUDAExecutionProvider")
            self.assertTrue(runner_cuda.use_iobinding)
            y1 = runner_cuda.run(x1)
            y2 = runner_cuda.run(x2)
            # Back-to-back call with x2 must NOT overwrite previously returned y1
            np.testing.assert_allclose(y1, [[48.0, 49.0]])
            np.testing.assert_allclose(y2, [[96.0, 97.0]])
            # Run cached path twice and mutate returned buffer
            y1_cached = runner_cuda.run(x1)
            y2_cached = runner_cuda.run(x2)
            np.testing.assert_allclose(y1_cached, [[48.0, 49.0]])
            np.testing.assert_allclose(y2_cached, [[96.0, 97.0]])
            y2_cached[:] = -999.0  # Caller mutation must NOT poison cached host output buffer
            y3 = runner_cuda.run(x2)
            np.testing.assert_allclose(y3, [[96.0, 97.0]])
            self.assertEqual(sess_cuda.bind_creates, 2)  # tmp discovery + 1 cached persistent binding

            # 3) CUDA Graph GPU-output pre-allocation without extra discovery pass
            sess_cg = _FakeSession()
            runner_cg = IOBindingSession(sess_cg, "CUDAExecutionProvider", use_gpu_output=True)
            y_cg1 = runner_cg.run(x1)
            y_cg2 = runner_cg.run(x2)
            np.testing.assert_allclose(y_cg1, [[48.0, 49.0]])
            np.testing.assert_allclose(y_cg2, [[96.0, 97.0]])
            y_cg1[:] = -1.0
            y_cg3 = runner_cg.run(x2)
            np.testing.assert_allclose(y_cg3, [[96.0, 97.0]])
            self.assertEqual(sess_cg.bind_creates, 1)

    def test_parallel_letterbox_parity_and_robux_greedy_skip(self):
        from types import SimpleNamespace
        from proofreader.pipeline.detector import _letterbox
        from proofreader.pipeline.resolver import SpatialResolver

        # In-place letterbox canvas matches standard letterbox exactly across aspect ratios
        canvas = np.empty((640, 640, 3), dtype=np.uint8)
        for shape in ((480, 1280, 3), (1080, 600, 3), (640, 640, 3)):
            rng_img = np.random.default_rng(7).integers(0, 255, shape, dtype=np.uint8)
            expected, s1, p1 = _letterbox(rng_img, (640, 640))
            actual, s2, p2 = _letterbox(rng_img, (640, 640), out=canvas)
            self.assertEqual(s1, s2)
            self.assertEqual(p1, p2)
            np.testing.assert_array_equal(actual, expected)

        # High-confidence valid Robux greedy decode skips beam search cleanly
        vocab_path = Path("src/assets/weights/ocr_vocab.txt")
        if not vocab_path.exists():
            vocab_path = Path("src/assets/release_v2/ocr_vocab.txt")
        rec = ONNXTextRecognizer.__new__(ONNXTextRecognizer)
        rec.vocab = ["<blank>", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ","]
        rec.robux_allowed_mask = np.ones(len(rec.vocab), dtype=bool)
        rec.use_beam_search = True
        probs = np.zeros((4, len(rec.vocab)), dtype=np.float32)
        probs[0, 2] = 0.99  # '1'
        probs[1, 0] = 0.99  # <blank>
        probs[2, 11] = 0.98  # ','
        probs[3, 1] = 0.99  # '0' -> Wait '1,0' invalid -> test '1,250'
        probs2 = np.zeros((6, len(rec.vocab)), dtype=np.float32)
        for t, tid in enumerate((2, 11, 3, 6, 1)):
            probs2[t, tid] = 0.99
        probs2[5, 0] = 0.99
        with patch.object(rec, "_beam_search_robux", side_effect=AssertionError("Should skip beam")):
            out_r = rec._decode_ctc(probs2, masked_robux=True)
        self.assertEqual(out_r.text, "1,250")

        # analyze_batch parallel n>=4 NHWC path matches single-image analyze()
        eng = TradeEngine.__new__(TradeEngine)
        eng.default_top_k = 3
        eng.model_version = "2.0.0"
        eng.provider = "TensorrtExecutionProvider"
        eng._executor = None
        eng.resolver = SpatialResolver()
        eng.fusion = MultimodalFusion(
            item_db=[{"id": 101, "name": "Domino Crown"}],
            id_to_index={101: 0},
            config=FusionConfig(),
        )

        class _FakeDet:
            is_nhwc_uint8 = True
            input_size = (640, 640)
            provider = "TensorrtExecutionProvider"

            def _det_for(self, img):
                return [
                    Detection(0, "item_card", 0.95, (10, 50, 150, 250), (0.01, 0.08, 0.2, 0.4)),
                    Detection(1, "item_thumb", 0.95, (20, 60, 140, 180), (0.02, 0.1, 0.18, 0.3)),
                    Detection(2, "item_name", 0.90, (20, 185, 140, 230), (0.02, 0.3, 0.18, 0.38)),
                ]

            def detect(self, img, conf_threshold=0.25):
                return self._det_for(img)

            def detect_preletterboxed_batch(self, images, canvas_b, metas, conf_threshold=0.25):
                self.last_canvas_shape = canvas_b.shape
                return [self._det_for(im) for im in images]

        eng.detector = _FakeDet()
        eng.embedder = SimpleNamespace(
            match_crops=lambda crops, **kw: [VisualMatchResult([101], [0.99], [0.91], 0.95) for _ in crops]
        )
        eng.ocr = SimpleNamespace(
            recognize_batch=lambda n, r: ([], []),
            parse_robux_int=ONNXTextRecognizer.parse_robux_int,
        )
        imgs = [np.full((600, 800, 3), i * 10, dtype=np.uint8) for i in range(5)]
        for im in imgs:
            im[80:140, 40:110] = 200  # non-blank mock thumbnail texture
        single_ids = [eng.analyze(im).outgoing.items[0].id for im in imgs]
        batch_preds = eng.analyze_batch(imgs)
        eng.close()
        self.assertEqual(eng.detector.last_canvas_shape, (5, 640, 640, 3))
        self.assertEqual([p.outgoing.items[0].id for p in batch_preds], single_ids)

    def test_joint_multiline_trie_continuation_and_price_line_drop(self):
        rec = ONNXTextRecognizer.__new__(ONNXTextRecognizer)
        rec.vocab = ["<blank>"] + list(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ,.-:/()"
        )
        rec.use_beam_search = True
        rec.set_item_names(["Domino Crown", "Valkyrie Helm", "Icedagger"])
        v_map = {ch: idx for idx, ch in enumerate(rec.vocab) if idx > 0}

        def _make_seq(items):
            expanded = []
            prev_ch = None
            for it in items:
                ch = it[0] if isinstance(it, tuple) else it
                if ch == prev_ch:
                    expanded.append(None)  # CTC blank required between repeated characters
                expanded.append(it)
                prev_ch = ch
            arr = np.full((len(expanded), len(rec.vocab)), 1e-4, dtype=np.float32)
            for t, it in enumerate(expanded):
                if it is None:
                    arr[t, 0] = 0.99
                elif isinstance(it, tuple):
                    c1, p1, c2, p2 = it
                    arr[t, v_map[c1]] = p1
                    arr[t, v_map[c2]] = p2
                else:
                    arr[t, v_map[it]] = 0.99
            return arr

        # Line 1: "Domino", Line 2: ambiguous 'G'/'C' ("Grown"=0.49 vs "Crown"=0.47) -> joint trie picks "Domino Crown"
        p1 = _make_seq(list("Domino"))
        p2 = _make_seq([("G", 0.49, "C", 0.47), "r", "o", "w", "n"])
        res_joint = rec._decode_multiline_joint([p1, p2])
        self.assertEqual(res_joint.text, "Domino Crown")

        # Duplicate price strip below valid catalog item name ("Icedagger" + "7,369") drops price line
        p_name = _make_seq(list("Icedagger"))
        p_price = _make_seq(list("7,369"))
        res_drop = rec._decode_multiline_joint([p_name, p_price])
        self.assertEqual(res_drop.text, "Icedagger")

    def test_robux_tta_trigger_selection_and_b4_grid_prior(self):
        from proofreader.pipeline.ocr import OCRTextResult
        from proofreader.pipeline.resolver import ResolvedRobuxBox, SpatialResolver

        # 1) TTA trigger gating: crisp high-conf skips; low-conf or single weak char triggers
        self.assertFalse(TradeEngine._needs_robux_tta(OCRTextResult("12,500", 0.95, [0.95] * 6)))
        self.assertTrue(TradeEngine._needs_robux_tta(OCRTextResult("12,500", 0.89, [0.89] * 6)))
        self.assertTrue(TradeEngine._needs_robux_tta(OCRTextResult("12,500", 0.93, [0.75, 0.99, 0.99, 0.99, 0.99, 0.99])))
        self.assertTrue(TradeEngine._needs_robux_tta(OCRTextResult("", 0.0, [])))

        # 2) Selection guards: trim_left drops leading coin-like '8' only with >= +0.04 conf jump & >= 2 digits left
        orig_coin = OCRTextResult("8773", 0.75, [0.60, 0.80, 0.82, 0.84])
        trim_ok = OCRTextResult("773", 0.88, [0.88, 0.88, 0.88])
        self.assertEqual(TradeEngine._select_best_robux_ocr(orig_coin, [("trim_left", trim_ok)]).text, "773")
        trim_weak = OCRTextResult("773", 0.77, [0.77, 0.77, 0.77])
        self.assertEqual(TradeEngine._select_best_robux_ocr(orig_coin, [("trim_left", trim_weak)]).text, "8773")
        # Protect real high-conf leading digit against trim_left
        orig_real = OCRTextResult("1250", 0.85, [0.85, 0.85, 0.85, 0.85])
        trim_chop = OCRTextResult("250", 0.95, [0.95, 0.95, 0.95])
        self.assertEqual(TradeEngine._select_best_robux_ocr(orig_real, [("trim_left", trim_chop)]).text, "1250")
        # Wide crop beats default when higher confidence valid digits
        wide_win = OCRTextResult("2,005", 0.92, [0.92] * 5)
        self.assertEqual(TradeEngine._select_best_robux_ocr(orig_coin, [("wide", wide_win)]).text, "2,005")

        # 3) _crop_robux_value modes produce valid sharpened crops
        img = np.full((120, 200, 3), 120, dtype=np.uint8)
        rbox = ResolvedRobuxBox(
            line=Detection(3, "robux_line", 0.95, (20, 40, 140, 62), (0.1, 0.33, 0.7, 0.52)),
            value=Detection(4, "robux_value", 0.90, (55, 42, 115, 60), (0.275, 0.35, 0.575, 0.5)),
        )
        c_wide = TradeEngine._crop_robux_value(img, rbox, pad_mode="wide", sharpen=True)
        c_tight = TradeEngine._crop_robux_value(img, rbox, pad_mode="tight", sharpen=True)
        c_trim = TradeEngine._crop_robux_value(img, rbox, pad_mode="trim_left", sharpen=True)
        self.assertIsNotNone(c_wide)
        self.assertGreaterEqual(c_wide.shape[0], 32)  # 2x cubic upscale for small <32px crops
        self.assertIsNotNone(c_tight)
        self.assertIsNotNone(c_trim)
        self.assertLess(c_trim.shape[1], c_tight.shape[1])

        # 4) B4 strict grid-prior [0.04, 0.12) admission: admits interior gap & child-backed slot 3, rejects empty slot
        dets = [
            Detection(0, "item_card", 0.98, (100, 100, 200, 240), (0.1, 0.1, 0.2, 0.24)),
            Detection(0, "item_card", 0.98, (220, 100, 320, 240), (0.22, 0.1, 0.32, 0.24)),
            Detection(0, "item_card", 0.98, (460, 100, 560, 240), (0.46, 0.1, 0.56, 0.24)),
            # Interior gap card at conf 0.08 -> admitted
            Detection(0, "item_card", 0.08, (340, 100, 440, 240), (0.34, 0.1, 0.44, 0.24)),
            # Trailing slot card at conf 0.05 with 0.035 thumb -> admitted
            Detection(0, "item_card", 0.05, (580, 100, 680, 240), (0.58, 0.1, 0.68, 0.24)),
            Detection(1, "item_thumb", 0.035, (585, 102, 675, 190), (0.585, 0.102, 0.675, 0.19)),
            # Far-off empty slot card at conf 0.05 without child -> rejected
            Detection(0, "item_card", 0.05, (820, 100, 920, 240), (0.82, 0.1, 0.92, 0.24)),
        ]
        adm = SpatialResolver._admit_intra_panel(dets, anchor_conf=0.25, intra_conf=0.12)
        self.assertEqual(sum(1 for d in adm if d.label == "item_card"), 5)
        self.assertEqual(sum(1 for d in adm if d.label == "item_thumb"), 1)

    def test_openvino_provider_options_and_analyze_stream_parity(self):
        from types import SimpleNamespace
        from proofreader.pipeline.resolver import SpatialResolver

        with patch(
            "proofreader.runtime.backend.ort.get_available_providers",
            return_value=["OpenVINOExecutionProvider", "CPUExecutionProvider"],
        ):
            with tempfile.TemporaryDirectory() as tmp:
                ov = RuntimeBackend(device="openvino", cache_dir=Path(tmp))
                opts = ov.selection.provider_options
                self.assertEqual(opts["device_type"], "CPU")
                self.assertGreaterEqual(opts["num_of_threads"], 1)
                self.assertTrue(Path(opts["cache_dir"]).exists())

                ov32 = RuntimeBackend(device="openvino", precision="fp32", cache_dir=Path(tmp))
                self.assertEqual(ov32.selection.provider_options["device_type"], "CPU_FP32")

        # Test analyze_stream double-buffered prefetch parity & ordering against analyze()
        eng = TradeEngine.__new__(TradeEngine)
        eng.default_top_k = 3
        eng.model_version = "2.0.0"
        eng.provider = "TensorrtExecutionProvider"
        eng._executor = None
        eng.resolver = SpatialResolver()
        eng.fusion = MultimodalFusion(
            item_db=[{"id": 101, "name": "Domino Crown"}, {"id": 102, "name": "Valkyrie Helm"}],
            id_to_index={101: 0, 102: 1},
            config=FusionConfig(),
        )

        class _SeqDet:
            is_nhwc_uint8 = True
            input_size = (640, 640)
            provider = "TensorrtExecutionProvider"

            def _det_for(self, img):
                # Encode image pixel value into bbox x1 so ordering mistakes fail immediately
                val = int(img[0, 0, 0])
                return [
                    Detection(0, "item_card", 0.95, (10 + val, 20, 150 + val, 120), (0.01, 0.06, 0.2, 0.4)),
                    Detection(1, "item_thumb", 0.95, (20 + val, 24, 140 + val, 84), (0.02, 0.08, 0.18, 0.28)),
                    Detection(2, "item_name", 0.90, (20 + val, 88, 140 + val, 114), (0.02, 0.29, 0.18, 0.38)),
                ]

            def detect(self, img, conf_threshold=0.25):
                return self._det_for(img)

            def detect_preletterboxed_batch(self, images, canvas_b, metas, conf_threshold=0.25):
                return [self._det_for(im) for im in images]

        eng.detector = _SeqDet()
        eng.embedder = SimpleNamespace(
            match_crops=lambda crops, **kw: [
                VisualMatchResult([101 if int(c[0, 0, 0]) % 2 == 0 else 102], [0.99], [0.91], 0.95)
                for c in crops
            ]
        )
        eng.ocr = SimpleNamespace(
            recognize_batch=lambda n, r: ([], []),
            parse_robux_int=ONNXTextRecognizer.parse_robux_int,
        )

        imgs = [np.full((300, 400, 3), i * 7, dtype=np.uint8) for i in range(11)]
        for im in imgs:
            im[35:65, 30 + int(im[0, 0, 0]):90 + int(im[0, 0, 0])] = 200  # keep [0,0,0] pixel intact
        expected = [eng.analyze(im) for im in imgs]
        # Pass generator (non-list iterable) with batch_size=4 to cover partial tail chunk + prefetch
        streamed = list(eng.analyze_stream((im for im in imgs), batch_size=4))
        self.assertEqual(list(eng.analyze_stream([], batch_size=4)), [])
        eng.close()
        self.assertEqual(len(streamed), len(expected))
        self.assertEqual(
            [p.outgoing.items[0].card_bbox for p in streamed],
            [p.outgoing.items[0].card_bbox for p in expected],
        )
        self.assertEqual(
            [p.outgoing.items[0].id for p in streamed],
            [p.outgoing.items[0].id for p in expected],
        )

    def test_determinism_letterbox_reuse_and_cudnn_search_forwarding(self):
        import os
        import subprocess
        import sys
        from types import SimpleNamespace
        from proofreader.assets import compute_sha256

        # 1) Trigram shortlist & fusion tie-breaking must be invariant to PYTHONHASHSEED
        snippet = (
            "import json; from proofreader.pipeline.fusion import FusionConfig, MultimodalFusion; "
            "db=[{'id': 200+i, 'name': f'Item {chr(65+(i%26))} {i:03d}'} for i in range(120)]; "
            "f=MultimodalFusion(db, {r['id']: i for i, r in enumerate(db)}, FusionConfig()); "
            "p=f.fuse_item(det_confidence=0.9, card_bbox=(0,0,10,10), thumb_bbox=None, "
            "name_bbox=(0,0,10,10), visual=None, ocr_raw_text='Item Z Q', ocr_confidence=0.6, "
            "ocr_triggered=True, top_k=5); "
            "print(json.dumps([(c.id, round(c.confidence, 8)) for c in p.top_k]))"
        )
        outs = []
        for seed in ("1", "42"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed
            env["PYTHONPATH"] = str(Path("src").resolve())
            proc = subprocess.run(
                [sys.executable, "-c", snippet],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outs.append(proc.stdout.strip())
        self.assertEqual(outs[0], outs[1])

        # 2) TradeEngine(warmup=False) vs TradeEngine(warmup=True) produce identical predictions
        rel_dir = Path("src/assets/release_v2")
        ex_img = Path("docs/assets/example.png")
        if (rel_dir / "manifest.json").exists() and ex_img.exists():
            e_cold = TradeEngine(device="cpu", bundle_dir=rel_dir, top_k=5, warmup=False)
            p_cold = e_cold.analyze(ex_img, top_k=5)
            e_cold.close()
            e_warm = TradeEngine(device="cpu", bundle_dir=rel_dir, top_k=5, warmup=True)
            p_warm = e_warm.analyze(ex_img, top_k=5)
            e_warm.close()
            self.assertEqual(p_cold.split_method, p_warm.split_method)
            self.assertEqual(p_cold.outgoing.robux_value, p_warm.outgoing.robux_value)
            self.assertEqual(p_cold.incoming.robux_value, p_warm.incoming.robux_value)
            self.assertEqual(
                [(i.id, i.card_bbox, i.ocr_raw_text) for i in p_cold.outgoing.items],
                [(i.id, i.card_bbox, i.ocr_raw_text) for i in p_warm.outgoing.items],
            )
            self.assertEqual(
                [(i.id, i.card_bbox, i.ocr_raw_text) for i in p_cold.incoming.items],
                [(i.id, i.card_bbox, i.ocr_raw_text) for i in p_warm.incoming.items],
            )

        # 3) Letterbox canvas reuse clears all border bands across landscape <-> portrait flips
        captured = []

        class _CapDetSess:
            def get_inputs(self):
                return [SimpleNamespace(name="images", type="tensor(uint8)", shape=["batch", 640, 640, 3])]

            def get_outputs(self):
                return [SimpleNamespace(name="output0")]

            def run(self, _out, feed):
                captured.append(feed["images"][0].copy())
                return [np.zeros((1, 10, 6), dtype=np.float32)]

        det_backend = MagicMock()
        det_backend.selection = SimpleNamespace(provider="CPUExecutionProvider")
        det_backend.create_session.return_value = (_CapDetSess(), "CPUExecutionProvider")
        det = ONNXDetector(Path("dummy.onnx"), det_backend)
        det.detect(np.full((1080, 1920, 3), 255, dtype=np.uint8))  # white landscape (top/bottom pad)
        det.detect(np.full((1600, 720, 3), 0, dtype=np.uint8))     # black portrait (left/right pad)
        det.detect(np.full((1080, 1920, 3), (0, 0, 255), dtype=np.uint8))  # red landscape

        gray = np.array([114, 114, 114], dtype=np.uint8)
        # First & third landscape images: 640x360 centered -> y in [0, 140) and [500, 640) must be pure gray
        for idx in (0, 2):
            self.assertTrue(np.all(captured[idx][:140, :, :] == gray))
            self.assertTrue(np.all(captured[idx][500:, :, :] == gray))
        # Second portrait image: 288x640 centered -> x in [0, 176) and [464, 640) must be pure gray
        self.assertTrue(np.all(captured[1][:, :176, :] == gray))
        self.assertTrue(np.all(captured[1][:, 464:, :] == gray))

        # 4) TradeEngine forwards cudnn_search="EXHAUSTIVE" on warmup=True and "HEURISTIC" on warmup=False
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp)
            names = [
                "detector_fp16.onnx", "embedder_fp16.onnx", "ocr_rec_fp16.onnx",
                "prototypes.npz", "fusion_config.json", "ocr_vocab.txt", "item_database.json",
            ]
            entries = {}
            for n in names:
                p = bdir / n
                if n.endswith(".json"):
                    p.write_text('[{"id": 101, "name": "Test"}]' if "item_" in n else "{}", encoding="utf-8")
                else:
                    p.write_bytes(b"ok")
                entries[n] = {"filename": n, "size": p.stat().st_size, "sha256": compute_sha256(p)}
            manifest = {
                "version": "2.0.0",
                "shared": {k: entries[k] for k in ("prototypes.npz", "fusion_config.json", "ocr_vocab.txt", "item_database.json")},
                "bundles": {
                    "fp16": {
                        "detector": entries["detector_fp16.onnx"],
                        "embedder": entries["embedder_fp16.onnx"],
                        "ocr_rec": entries["ocr_rec_fp16.onnx"],
                    }
                },
            }
            (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            seen_cudnn = []

            def _make_rb(device="auto", precision="auto", cache_dir=None, cudnn_search="HEURISTIC"):
                seen_cudnn.append((device, precision, cudnn_search))
                m = MagicMock(precision=precision)
                m.selection = MagicMock(provider="CUDAExecutionProvider", bundle_precision="fp16")
                return m

            with patch("proofreader.engine.RuntimeBackend", side_effect=_make_rb), \
                 patch("proofreader.engine.ONNXDetector", return_value=MagicMock(provider="CUDAExecutionProvider", input_size=(640, 640))), \
                 patch("proofreader.engine.VisualEmbedder", return_value=MagicMock(provider="CUDAExecutionProvider", id_to_index={101: 0}, input_size=(160, 160))), \
                 patch("proofreader.engine.ONNXTextRecognizer", return_value=MagicMock(provider="CUDAExecutionProvider")):
                TradeEngine(device="cuda", precision="fp16", bundle_dir=bdir, warmup=False)
                TradeEngine(device="cuda", precision="fp16", bundle_dir=bdir, warmup=True)

            self.assertEqual(seen_cudnn, [("cuda", "fp16", "HEURISTIC"), ("cuda", "fp16", "EXHAUSTIVE")])

    def test_suppress_unresolved_and_weak_ocr_only_junk_emissions(self):
        from types import SimpleNamespace
        from proofreader.pipeline.ocr import OCRTextResult
        from proofreader.pipeline.resolver import SpatialResolver

        db = [
            {"id": 101, "name": "Domino Crown"},
            {"id": 102, "name": "Virtual Commando"},
        ]
        fusion = MultimodalFusion(
            item_db=db,
            id_to_index={101: 0, 102: 1},
            config=FusionConfig(ood_ocr_threshold=0.50, min_acceptance_confidence=0.15),
        )
        # Weak partial match without thumbnail ("VividDeals Completed") must become unresolved
        weak = fusion.fuse_item(
            det_confidence=0.50,
            card_bbox=(0, 0, 150, 40),
            thumb_bbox=None,
            name_bbox=(2, 2, 148, 38),
            visual=None,
            ocr_raw_text="VividDeals Completed",
            ocr_confidence=0.99,
            ocr_triggered=True,
            top_k=2,
        )
        self.assertEqual(weak.decision_source, "unresolved")

        # Strong catalog match without thumbnail stays ocr_only
        strong = fusion.fuse_item(
            det_confidence=0.90,
            card_bbox=(0, 0, 150, 40),
            thumb_bbox=None,
            name_bbox=(2, 2, 148, 38),
            visual=None,
            ocr_raw_text="Domino Crown",
            ocr_confidence=0.95,
            ocr_triggered=True,
            top_k=2,
        )
        self.assertEqual(strong.decision_source, "ocr_only")
        self.assertEqual(strong.id, 101)

        # TradeEngine drops thumb-less unresolved junk boxes while keeping strong ocr_only cards
        eng = TradeEngine.__new__(TradeEngine)
        eng.default_top_k = 3
        eng.model_version = "2.0.0"
        eng.provider = "CPUExecutionProvider"
        eng._executor = None
        eng.resolver = SpatialResolver()
        eng.fusion = fusion
        eng.embedder = SimpleNamespace(match_crops=lambda crops, **kw: [])
        eng.ocr = SimpleNamespace(
            recognize_batch=lambda names, _rbx: (
                [
                    OCRTextResult("VividDeals Completed", 0.99, [0.99] * 20),
                    OCRTextResult("Domino Crown", 0.95, [0.95] * 12),
                ],
                [],
            ),
            parse_robux_int=ONNXTextRecognizer.parse_robux_int,
        )
        junk_card = Detection(0, "item_card", 0.50, (10, 20, 160, 60), (0.02, 0.04, 0.32, 0.12))
        junk_name = Detection(2, "item_name", 0.50, (12, 22, 158, 58), (0.024, 0.044, 0.316, 0.116))
        real_card = Detection(0, "item_card", 0.92, (180, 20, 330, 60), (0.36, 0.04, 0.66, 0.12))
        real_name = Detection(2, "item_name", 0.92, (182, 22, 328, 58), (0.364, 0.044, 0.656, 0.116))
        eng.detector = SimpleNamespace(
            detect=lambda img, conf_threshold=0.25: [junk_card, junk_name, real_card, real_name]
        )
        pred = eng.analyze(np.zeros((500, 500, 3), dtype=np.uint8))
        eng.close()
        self.assertEqual([it.id for it in pred.outgoing.items], [101])
        self.assertEqual(pred.outgoing.items[0].decision_source, "ocr_only")

    def test_resolver_header_disambiguation_edge_gap_and_four_slot_cap(self):
        from proofreader.pipeline.resolver import SpatialResolver

        res = SpatialResolver()

        # 1) Misclassified higher-conf outer incoming_header above row 1 + true header between rows -> 1 + 4
        dets_dual_hdr = [
            Detection(6, "incoming_header", 0.90, (15, 81, 160, 116), (0.03, 0.12, 0.31, 0.17)),
            Detection(6, "incoming_header", 0.85, (14, 388, 180, 421), (0.03, 0.56, 0.35, 0.61)),
            Detection(0, "item_card", 0.98, (17, 111, 128, 302), (0.03, 0.16, 0.25, 0.44)),
            Detection(0, "item_card", 0.98, (17, 417, 128, 590), (0.03, 0.61, 0.25, 0.86)),
            Detection(0, "item_card", 0.98, (131, 417, 242, 608), (0.25, 0.61, 0.47, 0.89)),
            Detection(0, "item_card", 0.98, (244, 417, 355, 609), (0.47, 0.61, 0.69, 0.89)),
            Detection(0, "item_card", 0.98, (358, 417, 470, 590), (0.70, 0.61, 0.91, 0.86)),
        ]
        lay_dual = res.resolve(dets_dual_hdr, image_size=(515, 687))
        self.assertEqual(lay_dual.split_method, "header_incoming")
        self.assertEqual(len(lay_dual.outgoing_cards), 1)
        self.assertEqual(len(lay_dual.incoming_cards), 4)

        # 2) Single misclassified incoming_header above all cards with clear inter-panel gap -> 1 + 3
        dets_single_outer = [
            Detection(6, "incoming_header", 0.83, (555, 61, 705, 100), (0.48, 0.10, 0.61, 0.16)),
            Detection(0, "item_card", 0.98, (559, 92, 698, 259), (0.49, 0.15, 0.61, 0.41)),
            Detection(0, "item_card", 0.98, (559, 384, 698, 552), (0.49, 0.61, 0.61, 0.88)),
            Detection(0, "item_card", 0.98, (702, 384, 841, 567), (0.61, 0.61, 0.73, 0.90)),
            Detection(0, "item_card", 0.98, (845, 384, 986, 568), (0.73, 0.61, 0.86, 0.90)),
        ]
        lay_gap = res.resolve(dets_single_outer, image_size=(1151, 630))
        self.assertEqual(lay_gap.split_method, "gap_heuristic")
        self.assertEqual(len(lay_gap.outgoing_cards), 1)
        self.assertEqual(len(lay_gap.incoming_cards), 3)

        # 3) Single-sided 2x2 tight incoming grid (small edge gap) stays 0 + 4
        dets_2x2 = [
            Detection(6, "incoming_header", 0.95, (20, 60, 180, 95), (0.04, 0.09, 0.36, 0.14)),
            Detection(0, "item_card", 0.98, (20, 100, 140, 280), (0.04, 0.14, 0.28, 0.40)),
            Detection(0, "item_card", 0.98, (150, 100, 270, 280), (0.30, 0.14, 0.54, 0.40)),
            Detection(0, "item_card", 0.98, (20, 295, 140, 475), (0.04, 0.42, 0.28, 0.68)),
            Detection(0, "item_card", 0.98, (150, 295, 270, 475), (0.30, 0.42, 0.54, 0.68)),
        ]
        lay_2x2 = res.resolve(dets_2x2, image_size=(500, 700))
        self.assertEqual(len(lay_2x2.outgoing_cards), 0)
        self.assertEqual(len(lay_2x2.incoming_cards), 4)

        # 4) 5 candidate cards on one side -> pruned to top 4 (real thumb beats thumb-less / low-conf)
        dets_5 = [
            Detection(6, "incoming_header", 0.95, (20, 400, 180, 435), (0.03, 0.57, 0.26, 0.62)),
            *[
                Detection(0, "item_card", 0.95, (20 + i * 110, 100, 120 + i * 110, 280), (0.03, 0.14, 0.17, 0.40))
                for i in range(4)
            ],
            *[
                Detection(1, "item_thumb", 0.95, (24 + i * 110, 104, 116 + i * 110, 200), (0.03, 0.15, 0.16, 0.29))
                for i in range(4)
            ],
            Detection(0, "item_card", 0.60, (460, 100, 560, 280), (0.65, 0.14, 0.80, 0.40)),  # 5th card, no thumb
        ]
        lay_cap = res.resolve(dets_5, image_size=(700, 700))
        self.assertEqual(len(lay_cap.outgoing_cards), 4)
        self.assertTrue(all(c.thumb is not None for c in lay_cap.outgoing_cards))

    def test_blank_placeholder_thumb_guard_and_wide_unsplit_ocr_fallback(self):
        from proofreader.pipeline.ocr import OCRTextResult

        # Flat unloaded thumbnail (even with bright corner badge) -> True (skip visual embedding)
        blank = np.full((120, 120, 3), 48, dtype=np.uint8)
        blank[95:115, 8:40] = 240  # bottom #serial badge
        blank[8:28, 8:28] = 200    # top-left chart icon
        self.assertTrue(TradeEngine._is_blank_thumbnail_crop(blank))

        # Real item with center visual texture -> False
        textured = np.full((120, 120, 3), 48, dtype=np.uint8)
        textured[35:60, 40:80] = (0, 0, 220)
        self.assertFalse(TradeEngine._is_blank_thumbnail_crop(textured))

        # Wide mis-split single-line crop ("moo Evil Skeptic" conf=0.79) triggers unsplit fallback -> exact catalog hit
        rec = ONNXTextRecognizer.__new__(ONNXTextRecognizer)
        rec.vocab = ["<blank>"] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ")
        rec.use_beam_search = True
        rec.set_item_names(["Evil Skeptic", "Evil Skeptic Face"])
        call_count = {"n": 0}

        def _fake_infer(strips):
            call_count["n"] += 1
            return [np.zeros((10, len(rec.vocab)), dtype=np.float32) for _ in strips]

        def _fake_joint(_pair):
            return OCRTextResult("moo Evil Skeptic", 0.79, [0.79] * 16, [("moo Evil Skeptic", 1.0)])

        def _fake_ctc(_arr, masked_robux=False, use_beam=None):
            return OCRTextResult("Evil Skeptic", 0.99, [0.99] * 12, [("Evil Skeptic", 1.0)])

        wide_crop = np.zeros((38, 217, 3), dtype=np.uint8)
        with patch("proofreader.pipeline.ocr._split_multiline_crop", return_value=[wide_crop[:15], wide_crop[15:]]), \
             patch.object(rec, "_run_bucketed_inference", side_effect=_fake_infer), \
             patch.object(rec, "_decode_multiline_joint", side_effect=_fake_joint), \
             patch.object(rec, "_decode_ctc", side_effect=_fake_ctc):
            item_res, _ = rec.recognize_batch([wide_crop], [])
        self.assertEqual(call_count["n"], 2)
        self.assertEqual(item_res[0].text, "Evil Skeptic")

    def test_robux_low_conf_line_orphan_guard_and_missing_value_recovery(self):
        from proofreader.pipeline.resolver import SpatialResolver

        res = SpatialResolver(recover_missing_rois=True)
        dets = [
            Detection(6, "incoming_header", 0.95, (20, 450, 180, 485), (0.03, 0.56, 0.26, 0.61)),
            # Weak outgoing robux_line (Total RAP false positive) -> rejected (< 0.40)
            Detection(3, "robux_line", 0.37, (20, 310, 600, 355), (0.03, 0.39, 0.86, 0.44)),
            Detection(4, "robux_value", 0.45, (520, 316, 595, 348), (0.74, 0.40, 0.85, 0.44)),
            # Confident incoming robux_line with missing robux_value -> recovered via _DEFAULT_ROBUX_VAL_REL
            Detection(3, "robux_line", 0.95, (20, 650, 600, 695), (0.03, 0.81, 0.86, 0.87)),
        ]
        lay = res.resolve(dets, image_size=(700, 800))
        self.assertIsNone(lay.outgoing_robux)
        self.assertIsNotNone(lay.incoming_robux)
        self.assertIsNotNone(lay.incoming_robux.value)

        # Mid-confidence truly orphan robux_value (USD/Total Value row, no robux_line) -> rejected (< 0.82)
        dets_orphan_low = [
            Detection(6, "incoming_header", 0.95, (20, 450, 180, 485), (0.03, 0.56, 0.26, 0.61)),
            Detection(4, "robux_value", 0.77, (500, 310, 580, 340), (0.71, 0.39, 0.83, 0.43)),
        ]
        lay_low = res.resolve(dets_orphan_low, image_size=(700, 800))
        self.assertIsNone(lay_low.outgoing_robux)

        # High-confidence orphan robux_value (>= 0.82) -> kept
        dets_orphan_hi = [
            Detection(6, "incoming_header", 0.95, (20, 450, 180, 485), (0.03, 0.56, 0.26, 0.61)),
            Detection(4, "robux_value", 0.88, (500, 310, 580, 340), (0.71, 0.39, 0.83, 0.43)),
        ]
        lay_hi = res.resolve(dets_orphan_hi, image_size=(700, 800))
        self.assertIsNotNone(lay_hi.outgoing_robux)


if __name__ == "__main__":
    unittest.main()
