from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..config import CANDIDATE_POOL_K, EMBEDDER_INPUT_SIZE
from ..runtime.backend import IOBindingSession, RuntimeBackend
from .fusion import VisualMatchResult


class VisualEmbedder:
    """ONNX visual embedder with full-bank temperature-calibrated prototype matching."""

    def __init__(
        self,
        model_path: Path,
        prototypes_path: Path,
        backend: RuntimeBackend,
        input_name: str = "images",
        input_layout: Optional[str] = None,
    ):
        with np.load(prototypes_path, allow_pickle=False) as bank:
            embs = bank["embeddings"].astype(np.float32)
            norms = np.maximum(np.linalg.norm(embs, axis=-1, keepdims=True), 1e-12)
            embs = (embs / norms).astype(np.float32)
            if embs.ndim == 3:
                self.num_classes, self.num_subcenters, self.embedding_dim = embs.shape
            elif embs.ndim == 2:
                self.num_classes, self.embedding_dim = embs.shape
                self.num_subcenters = 1
            else:
                raise ValueError(f"Expected 2D or 3D prototype array, got shape {embs.shape}")

            self.prototypes = embs
            self.prototypes_flat = np.ascontiguousarray(
                embs.reshape(self.num_classes * self.num_subcenters, self.embedding_dim)
            )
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
            trt_input_name=input_name,
            trt_input_layout=input_layout,
        )
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.is_nhwc_uint8 = "uint8" in self.input_meta.type
        if self.is_nhwc_uint8:
            self.input_dtype = np.uint8
        elif "float16" in self.input_meta.type:
            self.input_dtype = np.float16
        else:
            self.input_dtype = np.float32
        self._runner = IOBindingSession(self.session, self.provider)

    def preprocess_crops(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Resize crops into NHWC uint8 (folded graphs) or normalized NCHW float tensors."""
        tw, th = self.input_size
        if self.is_nhwc_uint8:
            resized = [cv2.resize(crop, (tw, th), interpolation=cv2.INTER_CUBIC) for crop in crops_bgr]
            return np.ascontiguousarray(np.stack(resized, axis=0))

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
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        batch_tensor = self.preprocess_crops(crops_bgr)
        is_cuda = self.provider == "CUDAExecutionProvider"
        # Fixed B=8 on CUDA avoids ORT's single-shape cuDNN plan thrashing across item counts.
        max_batch = 8 if is_cuda else 32
        chunks: list[np.ndarray] = []
        for start in range(0, len(crops_bgr), max_batch):
            sub = batch_tensor[start : start + max_batch]
            orig_b = len(sub)
            run_sub = sub
            if is_cuda and orig_b < max_batch:
                pad_tail = np.repeat(sub[-1:], max_batch - orig_b, axis=0)
                run_sub = np.concatenate([sub, pad_tail], axis=0)
            try:
                out = self._runner.run(run_sub)[:orig_b]
            except Exception:
                # Fallback if ONNX graph has fixed batch=1
                out = np.concatenate(
                    [
                        self.session.run(None, {self.input_name: sub[i : i + 1]})[0]
                        for i in range(orig_b)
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
        cos_all = embs @ self.prototypes_flat.T
        if self.num_subcenters > 1:
            cosines = cos_all.reshape(
                len(crops_bgr), self.num_classes, self.num_subcenters
            ).max(axis=-1)
        else:
            cosines = cos_all
        scaled_logits = (cosines * self.logit_scale) / self.temperature
        scaled_logits = scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
        exp_logits = np.exp(scaled_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        k = min(max(2, top_k), self.num_classes)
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
