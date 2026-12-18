from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..config import CANDIDATE_POOL_K, EMBEDDER_INPUT_SIZE
from ..runtime.backend import RuntimeBackend
from .fusion import VisualMatchResult


class VisualEmbedder:
    """ONNX visual embedder with full-bank temperature-calibrated prototype matching."""

    def __init__(
        self,
        model_path: Path,
        prototypes_path: Path,
        backend: RuntimeBackend,
    ):
        bank = np.load(prototypes_path, allow_pickle=False)
        embs = bank["embeddings"].astype(np.float32)
        norms = np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
        self.prototypes = (embs / norms).astype(np.float32)
        self.item_ids = bank["item_ids"].astype(np.int64)
        self.id_to_index = {int(iid): idx for idx, iid in enumerate(self.item_ids.tolist())}

        self.logit_scale = float(bank["logit_scale"]) if "logit_scale" in bank else 30.0
        self.temperature = float(bank["temperature"]) if "temperature" in bank else 1.0
        self.temperature = max(1e-4, self.temperature)

        if "input_size" in bank:
            sz = int(bank["input_size"])
            self.input_size = (sz, sz)
        else:
            self.input_size = EMBEDDER_INPUT_SIZE

        if "mean" in bank and "std" in bank:
            self.mean = bank["mean"].astype(np.float32).reshape(1, 1, 1, 3)
            self.std = bank["std"].astype(np.float32).reshape(1, 1, 1, 3)
        else:
            self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
            self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)

        tw, th = self.input_size
        self.session, self.provider = backend.create_session(
            model_path,
            trt_shape_profile=((1, 3, th, tw), (8, 3, th, tw), (32, 3, th, tw)),
        )
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.input_dtype = np.float16 if "float16" in self.input_meta.type else np.float32

    def preprocess_crops(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Vectorized OpenCV/NumPy batch preprocessing (BGR -> RGB, resize, normalize, NCHW)."""
        tw, th = self.input_size
        resized_rgb = [
            cv2.cvtColor(
                cv2.resize(crop, (tw, th), interpolation=cv2.INTER_CUBIC),
                cv2.COLOR_BGR2RGB,
            )
            for crop in crops_bgr
        ]
        batch = np.stack(resized_rgb, axis=0).astype(np.float32) / 255.0
        batch = (batch - self.mean) / self.std
        nchw = np.transpose(batch, (0, 3, 1, 2))
        if self.input_dtype == np.float16:
            nchw = nchw.astype(np.float16)
        return np.ascontiguousarray(nchw)

    def encode_crops(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, self.prototypes.shape[1]), dtype=np.float32)
        batch_tensor = self.preprocess_crops(crops_bgr)
        max_batch = 32
        chunks: list[np.ndarray] = []
        for start in range(0, len(crops_bgr), max_batch):
            sub = batch_tensor[start : start + max_batch]
            try:
                out = self.session.run(None, {self.input_name: sub})[0]
            except Exception:
                # Fallback if ONNX graph has fixed batch=1
                out = np.concatenate(
                    [
                        self.session.run(None, {self.input_name: sub[i : i + 1]})[0]
                        for i in range(len(sub))
                    ],
                    axis=0,
                )
            chunks.append(out)
        outputs = np.concatenate(chunks, axis=0)
        embs = outputs.astype(np.float32)
        norms = np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
        return embs / norms

    def match_crops(
        self,
        crops_bgr: list[np.ndarray],
        top_k: int = CANDIDATE_POOL_K,
        return_full: bool = True,
    ) -> list[VisualMatchResult]:
        if not crops_bgr:
            return []

        embs = self.encode_crops(crops_bgr)
        cosines = embs @ self.prototypes.T  # (B, N)
        scaled_logits = (cosines * self.logit_scale) / self.temperature
        scaled_logits = scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
        exp_logits = np.exp(scaled_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        k = min(max(2, top_k), self.prototypes.shape[0])
        results: list[VisualMatchResult] = []
        for i in range(len(crops_bgr)):
            row_probs = probs[i]
            row_cos = cosines[i]
            top_idx = np.argpartition(row_probs, -k)[-k:]
            top_idx = top_idx[np.argsort(row_probs[top_idx])[::-1]]

            top_ids = [int(self.item_ids[idx]) for idx in top_idx]
            top_probs = [float(row_probs[idx]) for idx in top_idx]
            top_cos = [float(row_cos[idx]) for idx in top_idx]
            margin = float(top_probs[0] - top_probs[1]) if len(top_probs) > 1 else float(top_probs[0])

            results.append(
                VisualMatchResult(
                    top_k_ids=top_ids,
                    top_k_probs=top_probs,
                    top_k_cosines=top_cos,
                    visual_margin=margin,
                    full_probs=row_probs if return_full else None,
                    full_cosines=row_cos if return_full else None,
                )
            )
        return results
