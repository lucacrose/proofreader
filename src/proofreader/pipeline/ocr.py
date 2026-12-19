from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Iterable, Optional
import unicodedata

import cv2
import numpy as np

from ..config import OCR_INPUT_HEIGHT, OCR_MAX_WIDTH, OCR_MIN_WIDTH
from ..runtime.backend import IOBindingSession, RuntimeBackend


@dataclass
class OCRTextResult:
    text: str
    confidence: float
    char_confidences: list[float]
    hypotheses: list[tuple[str, float]] = field(default_factory=list)


def _logaddexp(a: float, b: float) -> float:
    if a <= -1e20:
        return b
    if b <= -1e20:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


class _CatalogTrie:
    """Case-insensitive prefix trie over Roblox item names and word-boundary suffixes."""

    def __init__(self, item_names: Iterable[str], vocab: list[str]):
        self.children: list[dict[str, int]] = [{}]
        self.depths: list[int] = [0]
        self.terminal: list[bool] = [False]
        self.exact_lower: set[str] = set()

        # Map each lowercase char to exact vocab token indices present in the STR model
        self.char_to_tids: dict[str, list[int]] = {}
        self.dot_tids: list[int] = []
        for tid in range(1, len(vocab)):
            ch = vocab[tid]
            if not ch:
                continue
            self.char_to_tids.setdefault(ch.lower(), []).append(tid)
            if ch == ".":
                self.dot_tids.append(tid)

        inserted = 0
        for raw_name in item_names:
            ascii_norm = (
                unicodedata.normalize("NFKD", str(raw_name))
                .encode("ascii", "ignore")
                .decode("ascii")
            )
            clean = " ".join(ascii_norm.strip().split())
            if not clean:
                continue
            self.exact_lower.add(clean.lower())
            # Insert full name AND each word-boundary suffix so wrapped line 2 decodes cleanly
            starts = [0]
            for idx in range(1, len(clean)):
                if clean[idx - 1] in " -:/(":
                    starts.append(idx)
            for s in starts:
                sub = clean[s:].strip()
                if sub and all(ch.lower() in self.char_to_tids for ch in sub):
                    self._insert(sub.lower())
                    inserted += 1
        self.size = inserted

    def _insert(self, text: str) -> None:
        node = 0
        for ch in text:
            nxt = self.children[node].get(ch)
            if nxt is None:
                nxt = len(self.children)
                self.children[node][ch] = nxt
                self.children.append({})
                self.depths.append(self.depths[node] + 1)
                self.terminal.append(False)
            node = nxt
        self.terminal[node] = True

    def next_transitions(self, node: int, dot_count: int) -> tuple[tuple[int, int, int], ...]:
        """Yield (tid, next_node, next_dot_count) transitions valid from (node, dot_count)."""
        cache = getattr(self, "_trans_cache", None)
        if cache is None:
            cache = {}
            self._trans_cache = cache
        key = (node, dot_count)
        cached = cache.get(key)
        if cached is not None:
            return cached
        out: list[tuple[int, int, int]] = []
        if dot_count == 0:
            for ch, nxt_node in self.children[node].items():
                for tid in self.char_to_tids.get(ch, ()):
                    out.append((tid, nxt_node, 0))
        if self.depths[node] >= 4 and dot_count < 3 and self.dot_tids:
            for tid in self.dot_tids:
                out.append((tid, node, dot_count + 1))
        res = tuple(out)
        cache[key] = res
        return res


def _load_vocab(vocab_path: Path, vocab_dim: Optional[int] = None) -> list[str]:
    raw_lines = vocab_path.read_text(encoding="utf-8").splitlines()
    vocab = ["<blank>"] + raw_lines
    if not raw_lines or raw_lines[-1] != " ":
        vocab.append(" ")
    if vocab_dim is not None:
        while len(vocab) < vocab_dim:
            vocab.append(" ")
    return vocab


def _split_multiline_crop(crop_bgr: np.ndarray) -> list[np.ndarray]:
    """Split wrapped multi-line item_name crops into single-line strips using color gradients."""
    h, w = crop_bgr.shape[:2]
    if h < 22 or w < 8:
        return [crop_bgr]

    # Max gradient across BGR channels preserves chromatic text on colored backgrounds (e.g. green-on-salmon)
    dx = np.max(np.abs(np.diff(crop_bgr.astype(np.float32), axis=1)), axis=2)
    row_edge = np.percentile(dx, 86, axis=1)
    baseline = float(np.percentile(row_edge, 20))
    peak = float(np.max(row_edge))
    if peak - baseline < 6.0:
        return [crop_bgr]

    # Use 82nd percentile reference so one high-contrast price line doesn't drown softer item name rows
    ref_peak = max(baseline + 6.0, float(np.percentile(row_edge, 82)))
    thresh = baseline + 0.28 * (ref_peak - baseline)
    active = row_edge > thresh

    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for y in range(h):
        if active[y] and not in_run:
            in_run = True
            start = y
        elif not active[y] and in_run:
            in_run = False
            if (y - start) >= 5:
                runs.append((start, y))
    if in_run and (h - start) >= 5:
        runs.append((start, h))

    merged: list[tuple[int, int]] = []
    for s, e in runs:
        if merged and (s - merged[-1][1]) <= 1:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    if len(merged) > 2:
        med_h = float(np.median([e - s for s, e in merged]))
        min_keep = max(6, int(round(0.45 * med_h)))
        filtered = [(s, e) for s, e in merged if (e - s) >= min_keep]
        if filtered:
            merged = filtered[:3]

    # Quiet-half rescue: when one bright price row or badge dominates peak and hides a softer text row
    if len(merged) == 1 and h >= 26 and (w / float(max(1, h))) <= 6.5:
        s0, e0 = merged[0]
        if s0 >= max(10, int(round(0.38 * h))):
            top_slice = row_edge[: s0 - 1]
            if len(top_slice) >= 6 and (float(np.max(top_slice)) - baseline) >= 5.0:
                return [
                    crop_bgr[: min(h, s0 + 1), :],
                    crop_bgr[max(0, s0 - 1) : min(h, e0 + 2), :],
                ]
        elif (h - e0) >= max(10, int(round(0.38 * h))):
            bot_slice = row_edge[e0 + 1 :]
            if len(bot_slice) >= 6 and (float(np.max(bot_slice)) - baseline) >= 5.0:
                return [
                    crop_bgr[max(0, s0 - 2) : min(h, e0 + 1), :],
                    crop_bgr[max(0, e0 - 1) :, :],
                ]

    # Deep-valley split only for tightly stacked two-line runs (not single large-font glyphs)
    if len(merged) == 1 and (merged[0][1] - merged[0][0]) >= 22 and (w / float(max(1, h))) <= 6.0:
        s, e = merged[0]
        run_h = e - s
        mid_lo = s + int(round(0.34 * run_h))
        mid_hi = max(mid_lo + 1, s + int(round(0.66 * run_h)))
        y_val = mid_lo + int(np.argmin(row_edge[mid_lo:mid_hi]))
        if (y_val - s) >= 8 and (e - y_val) >= 8:
            top_pk = float(np.max(row_edge[s:y_val])) - baseline
            bot_pk = float(np.max(row_edge[y_val + 1 : e])) - baseline
            val_above = float(row_edge[y_val]) - baseline
            if min(top_pk, bot_pk) >= 8.0 and val_above <= 0.42 * min(top_pk, bot_pk):
                return [
                    crop_bgr[max(0, s - 2) : min(h, y_val + 2), :],
                    crop_bgr[max(0, y_val - 1) : min(h, e + 2), :],
                ]

    if len(merged) <= 1:
        return [crop_bgr]
    return [crop_bgr[max(0, s - 2) : min(h, e + 2), :] for s, e in merged]


def _maybe_stretch_contrast(crop_bgr: np.ndarray) -> np.ndarray:
    """Enhance low-contrast recolored UI crops on luminance (Y) without distorting chromatic hue."""
    ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0]
    lo, hi = np.percentile(y, (2, 98))
    if (hi - lo) >= 55.0 or (hi - lo) < 3.0:
        return crop_bgr
    y_st = (y.astype(np.float32) - float(lo)) * (220.0 / max(1.0, float(hi - lo))) + 18.0
    ycrcb[:, :, 0] = np.clip(y_st, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)


class ONNXTextRecognizer:
    """Recognition-only STR engine using PP-OCRv4-rec ONNX with aspect-ratio bucketing."""

    def __init__(
        self,
        model_path: Path,
        vocab_path: Path,
        backend: RuntimeBackend,
        width_bucket_step: int = 32,
        input_name: str = "x",
        input_layout: Optional[str] = None,
        item_names: Optional[Iterable[str]] = None,
    ):
        self.session, self.provider = backend.create_session(
            model_path,
            trt_shape_profile=(
                (1, 3, OCR_INPUT_HEIGHT, OCR_MIN_WIDTH),
                (4, 3, OCR_INPUT_HEIGHT, 160),
                (32, 3, OCR_INPUT_HEIGHT, OCR_MAX_WIDTH),
            ),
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
        self.width_bucket_step = width_bucket_step
        self._runner = IOBindingSession(self.session, self.provider)

        output_shape = self.session.get_outputs()[0].shape
        raw_vocab = _load_vocab(vocab_path)
        vocab_dim = (
            int(output_shape[-1])
            if output_shape and isinstance(output_shape[-1], int)
            else len(raw_vocab)
        )
        self.vocab = _load_vocab(vocab_path, vocab_dim=vocab_dim)
        self.robux_allowed_mask = np.zeros(vocab_dim, dtype=bool)
        self.robux_allowed_mask[0] = True  # CTC blank
        for idx, ch in enumerate(self.vocab):
            if idx < vocab_dim and ch in "0123456789,":
                self.robux_allowed_mask[idx] = True

        self._robux_digit_tids: list[tuple[int, str]] = [
            (idx, self.vocab[idx])
            for idx in range(1, vocab_dim)
            if self.vocab[idx] in "0123456789,"
        ]
        self.use_beam_search = True
        self._trie: Optional[_CatalogTrie] = None
        if item_names is not None:
            self.set_item_names(item_names)

    def set_item_names(self, item_names: Iterable[str]) -> None:
        """Build catalog prefix trie dynamically for constrained CTC beam search."""
        self._trie = _CatalogTrie(item_names, self.vocab)

    def _prepare_strip(self, strip_bgr: np.ndarray) -> np.ndarray:
        h, w = strip_bgr.shape[:2]
        safe_h = max(1, h)
        safe_w = max(1, w)
        enhanced = _maybe_stretch_contrast(strip_bgr)
        target_w = int(round(safe_w * (OCR_INPUT_HEIGHT / float(safe_h))))
        target_w = max(OCR_MIN_WIDTH, min(OCR_MAX_WIDTH, target_w))
        interp = cv2.INTER_CUBIC if safe_h < OCR_INPUT_HEIGHT else cv2.INTER_AREA
        return cv2.resize(enhanced, (target_w, OCR_INPUT_HEIGHT), interpolation=interp)

    def _run_bucketed_inference(self, strips: list[np.ndarray]) -> list[np.ndarray]:
        """Sort strips by width, pad each tight bucket with edge replication, and run ONNX."""
        if not strips:
            return []

        is_cuda = getattr(self, "provider", None) == "CUDAExecutionProvider"
        is_nhwc_u8 = bool(getattr(self, "is_nhwc_uint8", False))
        runner = getattr(self, "_runner", None)

        prepped = [self._prepare_strip(s) for s in strips]
        raw_outputs: list[Optional[np.ndarray]] = [None] * len(strips)
        if is_cuda:
            # Pin CUDA OCR to one fixed (B=8, W=OCR_MAX_WIDTH) shape to prevent cuDNN plan re-search.
            max_batch = 8
            buckets: list[list[tuple[int, np.ndarray]]] = [list(enumerate(prepped))]
        else:
            max_batch = 32
            indexed = sorted(enumerate(prepped), key=lambda pair: pair[1].shape[1])
            buckets = []
            for orig_idx, img in indexed:
                w = img.shape[1]
                if not buckets or (w - buckets[-1][0][1].shape[1]) > self.width_bucket_step:
                    buckets.append([(orig_idx, img)])
                else:
                    buckets[-1].append((orig_idx, img))

        for bucket in buckets:
            for start in range(0, len(bucket), max_batch):
                sub_bucket = bucket[start : start + max_batch]
                if is_cuda:
                    bucket_w = OCR_MAX_WIDTH
                else:
                    max_w = max(item[1].shape[1] for item in sub_bucket)
                    # Align to multiple of 8 for clean CNN downsampling
                    bucket_w = int(math.ceil(max_w / 8.0) * 8)

                batch_imgs = []
                for _, img in sub_bucket:
                    pad_r = bucket_w - img.shape[1]
                    if pad_r > 0:
                        edge_rows = min(2, img.shape[0])
                        border_band = np.concatenate(
                            [img[:edge_rows, :, :], img[-edge_rows:, :, :]], axis=0
                        )
                        pad_color = tuple(int(v) for v in np.median(border_band.reshape(-1, 3), axis=0))
                        img = cv2.copyMakeBorder(
                            img, 0, 0, 0, pad_r, cv2.BORDER_CONSTANT, value=pad_color
                        )
                    if is_nhwc_u8:
                        batch_imgs.append(img)
                    else:
                        normed = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
                        batch_imgs.append(np.transpose(normed, (2, 0, 1)))

                batch_tensor = np.ascontiguousarray(np.stack(batch_imgs, axis=0))
                if not is_nhwc_u8 and self.input_dtype == np.float16:
                    batch_tensor = batch_tensor.astype(np.float16)

                orig_b = len(sub_bucket)
                run_tensor = batch_tensor
                if is_cuda and orig_b < max_batch:
                    pad_tail = np.repeat(batch_tensor[-1:], max_batch - orig_b, axis=0)
                    run_tensor = np.concatenate([batch_tensor, pad_tail], axis=0)

                if runner is not None:
                    preds = runner.run(run_tensor)[:orig_b].astype(np.float32)
                else:
                    preds = self.session.run(None, {self.input_name: run_tensor})[0][:orig_b].astype(np.float32)
                for row_i, (orig_idx, img) in enumerate(sub_bucket):
                    # Trim timesteps proportional to actual unpadded width so padding doesn't emit junk
                    valid_steps = max(1, int(math.ceil(preds.shape[1] * (img.shape[1] / float(bucket_w)))))
                    raw_outputs[orig_idx] = preds[row_i, :valid_steps, :]

        return [arr for arr in raw_outputs if arr is not None]

    @staticmethod
    def _robux_dfa_step(state: tuple[str, int], ch: str) -> Optional[tuple[tuple[str, int], float]]:
        """Validate Roblox Robux grammar ^(0|[1-9]\\d{0,2}(,\\d{3})*)$ with low uncomma fallback."""
        phase, cnt = state
        if phase == "INIT":
            if ch == "0":
                return ("ZERO", 0), 0.0
            if "1" <= ch <= "9":
                return ("HEAD", 1), 0.0
            return None
        if phase == "ZERO":
            # Guard against border icon leading '0' (e.g., '093' -> 93) while still forbidding '000'
            if "1" <= ch <= "9":
                return ("HEAD", 1), -1.0
            return None
        if phase == "HEAD":
            if ch == ",":
                return ("GROUP", 0), 0.0
            if "0" <= ch <= "9":
                if cnt < 3:
                    return ("HEAD", cnt + 1), 0.0
                # Allow uncomma'd 4+ digits cleanly (thin commas often vanish on low-res crops)
                return ("NOCOMMA", 0), 0.0
            return None
        if phase == "NOCOMMA":
            if "0" <= ch <= "9":
                return ("NOCOMMA", 0), 0.0
            return None
        if phase == "GROUP":
            if cnt < 3 and "0" <= ch <= "9":
                return ("GROUP", cnt + 1), 0.0
            if cnt == 3 and ch == ",":
                return ("GROUP", 0), 0.0
            return None
        return None

    def _beam_search_robux(
        self, raw_probs: np.ndarray, beam_width: int = 8
    ) -> list[tuple[str, float, list[float]]]:
        t_len, vocab_dim = raw_probs.shape
        if t_len == 0:
            return []
        log_probs = np.log(np.maximum(raw_probs, 1e-12))
        probs_rows: list[list[float]] = raw_probs.tolist()
        lp_rows: list[list[float]] = log_probs.tolist()
        neg_inf = -1e25

        digit_tids = getattr(self, "_robux_digit_tids", None)
        if digit_tids is None:
            digit_tids = [
                (idx, self.vocab[idx])
                for idx in range(1, vocab_dim)
                if self.vocab[idx] in "0123456789,"
            ]
        digit_tids = [(tid, ch) for tid, ch in digit_tids if tid < vocab_dim]
        if not digit_tids:
            return []

        # Key: (text, state) -> (p_b, p_nb, p_tot, char_confs)
        beams: dict[tuple[str, tuple[str, int]], tuple[float, float, float, list[float]]] = {
            ("", ("INIT", 0)): (0.0, neg_inf, 0.0, [])
        }
        pending_blank = 0.0
        dfa_step = self._robux_dfa_step

        def _upd(
            target: dict[tuple[str, tuple[str, int]], tuple[float, float, float, list[float]]],
            k: tuple[str, tuple[str, int]],
            dp_b: float,
            dp_nb: float,
            confs: list[float],
        ) -> None:
            cur = target.get(k)
            if cur is None:
                p_tot = dp_nb if dp_b < -1e18 else dp_b
                target[k] = (dp_b, dp_nb, p_tot, confs)
                return
            cb, cnb, ctot, cconfs = cur
            if dp_b > -1e18:
                nb = dp_b if cb < -1e18 else _logaddexp(cb, dp_b)
                ntot = nb if cnb < -1e18 else _logaddexp(nb, cnb)
                target[k] = (nb, cnb, ntot, confs if dp_b > ctot else cconfs)
            else:
                nnb = dp_nb if cnb < -1e18 else _logaddexp(cnb, dp_nb)
                ntot = nnb if cb < -1e18 else _logaddexp(cb, nnb)
                target[k] = (cb, nnb, ntot, confs if dp_nb > ctot else cconfs)

        for t in range(t_len):
            row_p = probs_rows[t]
            row_lp = lp_rows[t]
            log_blank = row_lp[0]
            active_toks = [
                (tid, ch, row_lp[tid], row_p[tid])
                for tid, ch in digit_tids
                if row_p[tid] >= 5e-3
            ]
            if not active_toks:
                pending_blank += log_blank
                continue

            if pending_blank != 0.0:
                beams = {
                    k: (pt + pending_blank, neg_inf, pt + pending_blank, confs)
                    for k, (_, _, pt, confs) in beams.items()
                }
                pending_blank = 0.0

            next_beams: dict[tuple[str, tuple[str, int]], tuple[float, float, float, list[float]]] = {}
            for (text, state), (p_b, p_nb, p_tot, confs) in beams.items():
                _upd(next_beams, (text, state), p_tot + log_blank, neg_inf, confs)
                last_ch = text[-1] if text else ""

                for tid, ch, tok_lp, tok_p in active_toks:
                    if text and ch == last_ch:
                        # Non-blank repeats collapse into current suffix cleanly
                        new_confs = list(confs)
                        if new_confs and tok_p > new_confs[-1]:
                            new_confs[-1] = tok_p
                        _upd(next_beams, (text, state), neg_inf, p_nb + tok_lp, new_confs)
                        if p_b > -1e15:
                            step = dfa_step(state, ch)
                            if step is not None:
                                nxt_state, penalty = step
                                _upd(
                                    next_beams,
                                    (text + ch, nxt_state),
                                    neg_inf,
                                    p_b + tok_lp + penalty,
                                    confs + [tok_p],
                                )
                    else:
                        step = dfa_step(state, ch)
                        if step is not None:
                            nxt_state, penalty = step
                            _upd(
                                next_beams,
                                (text + ch, nxt_state),
                                neg_inf,
                                p_tot + tok_lp + penalty,
                                confs + [tok_p],
                            )

            ranked = [(v[2], k, v) for k, v in next_beams.items()]
            ranked.sort(reverse=True)
            beams = {k: v for _, k, v in ranked[:beam_width]}

        if pending_blank != 0.0:
            beams = {
                k: (pt + pending_blank, neg_inf, pt + pending_blank, confs)
                for k, (_, _, pt, confs) in beams.items()
            }

        completed: list[tuple[float, str, list[float]]] = []
        fallback: list[tuple[float, str, list[float]]] = []
        empty_score = neg_inf
        for (text, (phase, cnt)), (_, _, score, confs) in beams.items():
            if not text:
                empty_score = max(empty_score, score)
                continue
            is_valid = phase in ("ZERO", "HEAD", "NOCOMMA") or (phase == "GROUP" and cnt == 3)
            if is_valid:
                completed.append((score, text, confs))
            else:
                fallback.append((score, text, confs))

        pool = completed if completed else fallback
        if not pool:
            return []
        pool.sort(key=lambda x: x[0], reverse=True)
        top_score = pool[0][0]
        # Never emit ultra-low-confidence noise when all-blank hypothesis wins cleanly
        if empty_score > top_score + 1.5 and self._geom_confidence(pool[0][2]) < 0.08:
            return []
        return [
            (txt, float(math.exp(max(-30.0, sc - top_score))), confs)
            for sc, txt, confs in pool[:3]
        ]

    def _beam_search_text(
        self,
        raw_probs: np.ndarray,
        *,
        trie: Optional[_CatalogTrie] = None,
        beam_width: int = 10,
        init_beams: Optional[dict[tuple[str, int, int], tuple[float, float, float, list[float]]]] = None,
        return_beams: bool = False,
    ):
        t_len, vocab_dim = raw_probs.shape
        if t_len == 0:
            return ([], {}) if return_beams else []
        log_probs = np.log(np.maximum(raw_probs, 1e-12))
        probs_rows: list[list[float]] = raw_probs.tolist()
        lp_rows: list[list[float]] = log_probs.tolist()
        frame_best_nb: list[float] = (
            raw_probs[:, 1:vocab_dim].max(axis=1).tolist()
            if vocab_dim > 1
            else [0.0] * t_len
        )
        neg_inf = -1e25
        vocab = self.vocab
        vocab_len = len(vocab)

        def _upd_beam(
            target: dict,
            k: object,
            dp_b: float,
            dp_nb: float,
            confs: list[float],
        ) -> None:
            cur = target.get(k)
            if cur is None:
                p_tot = dp_nb if dp_b < -1e18 else dp_b
                target[k] = (dp_b, dp_nb, p_tot, confs)
                return
            cb, cnb, ctot, cconfs = cur
            if dp_b > -1e18:
                nb = dp_b if cb < -1e18 else _logaddexp(cb, dp_b)
                ntot = nb if cnb < -1e18 else _logaddexp(nb, cnb)
                target[k] = (nb, cnb, ntot, confs if dp_b > ctot else cconfs)
            else:
                nnb = dp_nb if cnb < -1e18 else _logaddexp(cnb, dp_nb)
                ntot = nnb if cb < -1e18 else _logaddexp(cb, nnb)
                target[k] = (cb, nnb, ntot, confs if dp_nb > ctot else cconfs)

        if trie is None:
            # Key: text -> (p_b, p_nb, p_tot, confs)
            beams_u: dict[str, tuple[float, float, float, list[float]]] = {
                "": (0.0, neg_inf, 0.0, [])
            }
            for t in range(t_len):
                row_p = probs_rows[t]
                row_lp = lp_rows[t]
                log_blank = row_lp[0]
                best_nb_prob = frame_best_nb[t]
                if best_nb_prob < 1e-3:
                    beams_u = {
                        k: (pt + log_blank, neg_inf, pt + log_blank, confs)
                        for k, (_, _, pt, confs) in beams_u.items()
                    }
                    continue
                row_p_slice = raw_probs[t, 1:vocab_dim]
                cand_tids = [
                    int(idx)
                    for idx in np.argsort(-row_p_slice)[:8] + 1
                    if row_p[int(idx)] >= 1e-4
                ]
                next_u: dict[str, tuple[float, float, float, list[float]]] = {}

                for text, (p_b, p_nb, p_tot, confs) in beams_u.items():
                    _upd_beam(next_u, text, p_tot + log_blank, neg_inf, confs)
                    last_ch = text[-1] if text else ""
                    for tid in cand_tids:
                        if tid >= vocab_len:
                            continue
                        ch = vocab[tid]
                        tok_lp = row_lp[tid]
                        tok_p = row_p[tid]
                        if text and ch == last_ch:
                            new_confs = list(confs)
                            if new_confs and tok_p > new_confs[-1]:
                                new_confs[-1] = tok_p
                            _upd_beam(next_u, text, neg_inf, p_nb + tok_lp, new_confs)
                            if p_b > -1e15:
                                _upd_beam(next_u, text + ch, neg_inf, p_b + tok_lp, confs + [tok_p])
                        else:
                            _upd_beam(next_u, text + ch, neg_inf, p_tot + tok_lp, confs + [tok_p])

                ranked_u = [(v[2], k, v) for k, v in next_u.items()]
                ranked_u.sort(reverse=True)
                beams_u = {k: v for _, k, v in ranked_u[:beam_width]}

            out_u: list[tuple[float, str, list[float]]] = []
            seen_u: set[str] = set()
            for text, (_, _, p_tot, confs) in beams_u.items():
                cleaned = text.strip()
                if not cleaned or cleaned in seen_u:
                    continue
                seen_u.add(cleaned)
                out_u.append((p_tot, cleaned, confs))
            out_u.sort(key=lambda x: x[0], reverse=True)
            return out_u

        # Catalog Trie constrained beam search: key (text, node, dot_count) -> (p_b, p_nb, p_tot, confs)
        max_frame_nb = max(frame_best_nb) if frame_best_nb else 0.0
        if init_beams is None and max_frame_nb < 0.12:
            return ([], {}) if return_beams else []

        beams_t: dict[tuple[str, int, int], tuple[float, float, float, list[float]]] = (
            dict(init_beams)
            if init_beams
            else {("", 0, 0): (0.0, neg_inf, 0.0, [])}
        )
        space_tids = [tid for tid in trie.char_to_tids.get(" ", ()) if tid < vocab_dim]
        max_branch = beam_width
        next_transitions = trie.next_transitions
        vocab_lower = [vocab[i].lower() if i < vocab_len and vocab[i] else "" for i in range(vocab_dim)]
        k_top = min(10, max(0, vocab_dim - 1))
        if k_top > 0:
            raw_slice = raw_probs[:, 1:vocab_dim]
            if (vocab_dim - 1) > k_top:
                part_idx = np.argpartition(-raw_slice, k_top, axis=1)[:, :k_top]
                part_vals = np.take_along_axis(raw_slice, part_idx, axis=1)
                sort_ord = np.argsort(-part_vals, axis=1)
                top_rel_mat: list[list[int]] = (np.take_along_axis(part_idx, sort_ord, axis=1) + 1).tolist()
            else:
                top_rel_mat = (np.argsort(-raw_slice, axis=1) + 1).tolist()
        else:
            top_rel_mat = [[] for _ in range(t_len)]
        trie_children = trie.children
        trie_depths = trie.depths
        pending_blank = 0.0
        for t in range(t_len):
            best_nb_prob = frame_best_nb[t]
            row_lp = lp_rows[t]
            log_blank = row_lp[0]
            if best_nb_prob < 1e-2:
                pending_blank += log_blank
                continue

            if pending_blank != 0.0:
                beams_t = {
                    k: (pt + pending_blank, neg_inf, pt + pending_blank, confs)
                    for k, (_, _, pt, confs) in beams_t.items()
                }
                pending_blank = 0.0

            row_p = probs_rows[t]
            cand_thresh = max(1e-2, 0.03 * best_nb_prob)
            active_tokens: list[tuple[str, int, float, float]] = []
            for tid in top_rel_mat[t]:
                tp = row_p[tid]
                if tp < cand_thresh:
                    break
                ch_l = vocab_lower[tid]
                if ch_l:
                    active_tokens.append((ch_l, tid, row_lp[tid], tp))

            next_t: dict[tuple[str, int, int], tuple[float, float, float, list[float]]] = {}

            for b_key, (p_b, p_nb, p_tot, confs) in beams_t.items():
                text, node, dots = b_key
                dp_b = p_tot + log_blank
                cur = next_t.get(b_key)
                if cur is None:
                    next_t[b_key] = (dp_b, neg_inf, dp_b, confs)
                else:
                    cb, cnb, ctot, cconfs = cur
                    nb = dp_b if cb < -1e18 else _logaddexp(cb, dp_b)
                    ntot = nb if cnb < -1e18 else _logaddexp(nb, cnb)
                    next_t[b_key] = (nb, cnb, ntot, confs if dp_b > ctot else cconfs)

                if text == "" and node == 0:
                    for stid in space_tids:
                        if row_p[stid] >= cand_thresh:
                            _upd_beam(next_t, b_key, neg_inf, p_tot + row_lp[stid], confs)

                node_ch = trie_children[node]
                allow_dot = trie_depths[node] >= 4 and dots < 3
                valid_tr: list[tuple[int, int, int, float, float]] = []
                if dots == 0 and node_ch:
                    for ch_l, tid, tok_lp, tok_p in active_tokens:
                        nxt_node = node_ch.get(ch_l)
                        if nxt_node is not None:
                            valid_tr.append((tid, nxt_node, 0, tok_lp, tok_p))
                            if len(valid_tr) >= max_branch:
                                break
                if allow_dot and len(valid_tr) < max_branch:
                    for ch_l, tid, tok_lp, tok_p in active_tokens:
                        if ch_l == ".":
                            valid_tr.append((tid, node, dots + 1, tok_lp, tok_p))
                            if len(valid_tr) >= max_branch:
                                break

                if not valid_tr:
                    continue

                last_ch = text[-1] if text else ""
                for tid, nxt_node, nxt_dots, tok_lp, tok_p in valid_tr:
                    ch = vocab[tid]
                    if text and ch == last_ch:
                        new_confs = list(confs)
                        if new_confs and tok_p > new_confs[-1]:
                            new_confs[-1] = tok_p
                        _upd_beam(next_t, b_key, neg_inf, p_nb + tok_lp, new_confs)
                        if p_b > -1e15:
                            nxt_k = (text + ch, nxt_node, nxt_dots)
                            dp_nb = p_b + tok_lp
                            if nxt_k not in next_t:
                                next_t[nxt_k] = (neg_inf, dp_nb, dp_nb, confs + [tok_p])
                            else:
                                _upd_beam(next_t, nxt_k, neg_inf, dp_nb, confs + [tok_p])
                    else:
                        nxt_k = (text + ch, nxt_node, nxt_dots)
                        dp_nb = p_tot + tok_lp
                        if nxt_k not in next_t:
                            next_t[nxt_k] = (neg_inf, dp_nb, dp_nb, confs + [tok_p])
                        else:
                            _upd_beam(next_t, nxt_k, neg_inf, dp_nb, confs + [tok_p])

            ranked_t = [(v[2], k, v) for k, v in next_t.items()]
            ranked_t.sort(reverse=True)
            beams_t = {k: v for _, k, v in ranked_t[:beam_width]}

        if pending_blank != 0.0:
            beams_t = {
                k: (pt + pending_blank, neg_inf, pt + pending_blank, confs)
                for k, (_, _, pt, confs) in beams_t.items()
            }

        best_by_lower: dict[str, tuple[float, str, list[float]]] = {}
        for (text, node, dots), (_, _, sc, confs) in beams_t.items():
            cleaned = text.strip()
            if not cleaned:
                continue
            if trie.terminal[node]:
                sc += 0.25
            key_l = cleaned.lower()
            prev = best_by_lower.get(key_l)
            if prev is None or sc > prev[0]:
                best_by_lower[key_l] = (sc, cleaned, confs)
        out_t = sorted(best_by_lower.values(), key=lambda x: x[0], reverse=True)
        if return_beams:
            return out_t, beams_t
        return out_t

    @staticmethod
    def _to_probs(timestep_scores: np.ndarray) -> np.ndarray:
        row_sum = float(np.sum(timestep_scores[0])) if len(timestep_scores) > 0 else 1.0
        if abs(row_sum - 1.0) > 0.05 or np.min(timestep_scores) < 0.0:
            return _softmax(timestep_scores)
        return timestep_scores

    def _greedy_text_with_logprob(self, raw_probs: np.ndarray) -> tuple[str, list[float], float]:
        pred_ids = np.argmax(raw_probs, axis=-1)
        prev = 0
        g_chars: list[str] = []
        g_confs: list[float] = []
        g_log_prob = 0.0
        for t, tid_raw in enumerate(pred_ids):
            tid = int(tid_raw)
            g_log_prob += math.log(max(float(raw_probs[t, tid]), 1e-12))
            if tid != 0 and tid != prev and tid < len(self.vocab):
                g_chars.append(self.vocab[tid])
                g_confs.append(float(raw_probs[t, tid]))
            prev = tid
        return "".join(g_chars).strip(), g_confs, g_log_prob

    def _decode_multiline_joint(self, scores_list: list[np.ndarray]) -> OCRTextResult:
        """Jointly decode wrapped 2-line crops by carrying Line 1's live CatalogTrie states into Line 2."""
        trie = getattr(self, "_trie", None)
        if len(scores_list) != 2 or not getattr(self, "use_beam_search", False) or trie is None:
            line_res = [self._decode_ctc(s, masked_robux=False) for s in scores_list]
            return self._combine_line_results(line_res)

        probs1 = self._to_probs(scores_list[0])
        probs2 = self._to_probs(scores_list[1])
        g1_txt, g1_confs, g1_lp = self._greedy_text_with_logprob(probs1)
        g2_txt, g2_confs, g2_lp = self._greedy_text_with_logprob(probs2)
        g_joined = " ".join(p for p in (g1_txt, g2_txt) if p).strip()
        g_all_confs = g1_confs + g2_confs
        g_geom = self._geom_confidence(g_all_confs)
        min_g_conf = min(g_all_confs) if g_all_confs else 0.0
        if g_joined and g_joined.lower() in trie.exact_lower and min_g_conf >= 0.85:
            return OCRTextResult(
                text=g_joined,
                confidence=g_geom,
                char_confidences=g_all_confs,
                hypotheses=[(g_joined, 1.0)],
            )

        _, beams1 = self._beam_search_text(
            probs1, trie=trie, beam_width=6, return_beams=True
        )
        neg_inf = -1e25
        line2_seed: dict[tuple[str, int, int], tuple[float, float, float, list[float]]] = {}
        top_b1 = max((v[2] for v in beams1.values()), default=0.0)
        for (t1, node1, dots1), (_, _, pt1, confs1) in beams1.items():
            clean1 = t1.strip()
            if dots1 != 0 or not clean1:
                continue
            rel1 = pt1 - top_b1
            sp_node = trie.children[node1].get(" ") if node1 < len(trie.children) else None
            if sp_node is not None:
                k_sp = (t1 + " ", sp_node, 0)
                prev_sp = line2_seed.get(k_sp)
                if prev_sp is None or rel1 > prev_sp[2]:
                    line2_seed[k_sp] = (rel1, neg_inf, rel1, list(confs1))
            if clean1[-1] in "-/:(" and node1 > 0:
                k_hyph = (t1, node1, 0)
                prev_h = line2_seed.get(k_hyph)
                if prev_h is None or rel1 - 0.1 > prev_h[2]:
                    line2_seed[k_hyph] = (rel1 - 0.1, neg_inf, rel1 - 0.1, list(confs1))

        # Root fallback lets Line 2 decode independently if Line 1 is completely occluded/noisy
        fallback_pen = -3.5 if line2_seed else 0.0
        line2_seed[("", 0, 0)] = (fallback_pen, neg_inf, fallback_pen, [])

        joint_cands = self._beam_search_text(
            probs2, trie=trie, beam_width=6, init_beams=line2_seed
        )
        # Check if strip 2 is a duplicate Robux price line below a catalog item name on strip 1
        g2_digits = sum(1 for ch in g2_txt if ch.isdigit())
        line2_looks_price = bool(
            g2_txt and (g2_digits >= 2 or (g2_digits >= 1 and "," in g2_txt))
            and not (joint_cands and joint_cands[0][1].lower() in trie.exact_lower)
        )
        if line2_looks_price:
            term1 = [
                (pt1, t1.strip(), confs1)
                for (t1, node1, dots1), (_, _, pt1, confs1) in beams1.items()
                if dots1 == 0 and t1.strip() and trie.terminal[node1]
            ]
            if g1_txt and g1_txt.lower() in trie.exact_lower:
                term1.append((g1_lp + 0.5, g1_txt, g1_confs))
            if term1:
                term1.sort(key=lambda x: x[0], reverse=True)
                _, win1_txt, win1_confs = term1[0]
                return OCRTextResult(
                    text=win1_txt,
                    confidence=self._geom_confidence(win1_confs),
                    char_confidences=win1_confs,
                    hypotheses=[(win1_txt, 1.0)],
                )

        if g_joined:
            best_txt = g_joined
            best_confs = g_all_confs
            joint_top_sc = (top_b1 + joint_cands[0][0]) if joint_cands else -1e25
            g_total_lp = g1_lp + g2_lp
            if joint_cands:
                _, trie_txt, trie_confs = joint_cands[0]
                if (
                    joint_top_sc >= g_total_lp - 0.8
                    and len(trie_txt) >= max(3, int(0.85 * len(g_joined)))
                    and not (g_joined.endswith(".") and not trie_txt.endswith("."))
                ):
                    best_txt = trie_txt
                    best_confs = trie_confs
            hyps: list[tuple[str, float]] = [(best_txt, 1.0)]
            seen_l = {best_txt.lower()}
            top_ref = max(g_total_lp, joint_top_sc)
            cand_pool = (
                [(-0.05, g_joined, g_all_confs)] if g_joined.lower() not in seen_l else []
            ) + [(top_b1 + sc, txt, cf) for sc, txt, cf in joint_cands[:3]]
            for sc, txt, _ in cand_pool:
                k = txt.lower()
                if k in seen_l or len(txt) < 3:
                    continue
                rel = 0.95 if sc == -0.05 else float(math.exp(max(-12.0, min(0.0, sc - top_ref))))
                if rel >= 0.25:
                    seen_l.add(k)
                    hyps.append((txt, rel))
                if len(hyps) >= 3:
                    break
            return OCRTextResult(
                text=best_txt,
                confidence=self._geom_confidence(best_confs),
                char_confidences=best_confs,
                hypotheses=hyps,
            )
        if joint_cands:
            top_sc, best_txt, best_confs = joint_cands[0]
            return OCRTextResult(
                text=best_txt,
                confidence=self._geom_confidence(best_confs),
                char_confidences=best_confs,
                hypotheses=[
                    (t, float(math.exp(max(-12.0, sc - top_sc))))
                    for sc, t, _ in joint_cands[:3]
                ],
            )
        return OCRTextResult("", 0.0, [])

    def _combine_line_results(self, line_res: list[OCRTextResult]) -> OCRTextResult:
        if not line_res:
            return OCRTextResult("", 0.0, [])
        if len(line_res) == 1:
            return line_res[0]
        texts = [r.text for r in line_res if r.text]
        joined = " ".join(texts).strip()
        all_confs = [c for r in line_res for c in r.char_confidences]
        geom = self._geom_confidence(all_confs)
        combined_hyps: list[tuple[str, float]] = [(joined, 1.0)] if joined else []
        seen_h: set[str] = {joined.lower()} if joined else set()
        if len(line_res) == 2:
            h1 = line_res[0].hypotheses[:2] or ([(line_res[0].text, 1.0)] if line_res[0].text else [])
            h2 = line_res[1].hypotheses[:2] or ([(line_res[1].text, 1.0)] if line_res[1].text else [])
            pairs = [
                (f"{t1} {t2}".strip(), float(p1 * p2))
                for t1, p1 in h1
                for t2, p2 in h2
                if f"{t1} {t2}".strip()
            ]
            pairs.sort(key=lambda x: x[1], reverse=True)
            for txt_p, pr in pairs:
                if txt_p.lower() not in seen_h:
                    seen_h.add(txt_p.lower())
                    combined_hyps.append((txt_p, pr))
        return OCRTextResult(
            text=joined,
            confidence=geom,
            char_confidences=all_confs,
            hypotheses=combined_hyps[:3],
        )

    @staticmethod
    def _geom_confidence(char_confs: list[float]) -> float:
        if not char_confs:
            return 0.0
        log_sum = sum(math.log(max(c, 1e-8)) for c in char_confs)
        return float(math.exp(log_sum / len(char_confs)))

    def _decode_ctc(
        self,
        timestep_scores: np.ndarray,
        *,
        masked_robux: bool = False,
        use_beam: Optional[bool] = None,
    ) -> OCRTextResult:
        # Handle either probability outputs (rows sum ~1) or raw logits
        row_sum = float(np.sum(timestep_scores[0])) if len(timestep_scores) > 0 else 1.0
        if abs(row_sum - 1.0) > 0.05 or np.min(timestep_scores) < 0.0:
            raw_probs = _softmax(timestep_scores)
        else:
            raw_probs = timestep_scores

        beam_enabled = bool(getattr(self, "use_beam_search", False)) if use_beam is None else bool(use_beam)

        if masked_robux and beam_enabled:
            vocab_dim = raw_probs.shape[-1]
            mask = self.robux_allowed_mask[:vocab_dim]
            pred_ids = np.argmax(np.where(mask[None, :], raw_probs, -1.0), axis=-1)
            prev = 0
            r_chars: list[str] = []
            r_confs: list[float] = []
            state: tuple[str, int] = ("INIT", 0)
            dfa_ok = True
            for t, tid_raw in enumerate(pred_ids):
                tid = int(tid_raw)
                if tid != 0 and tid != prev and tid < len(self.vocab):
                    ch = self.vocab[tid]
                    step = self._robux_dfa_step(state, ch)
                    if step is None or step[1] < 0.0:
                        dfa_ok = False
                        break
                    state = step[0]
                    r_chars.append(ch)
                    r_confs.append(float(raw_probs[t, tid]))
                prev = tid
            if (
                dfa_ok
                and r_confs
                and min(r_confs) >= 0.96
                and (
                    state[0] in ("ZERO", "HEAD", "NOCOMMA")
                    or (state[0] == "GROUP" and state[1] == 3)
                )
            ):
                g_robux = "".join(r_chars)
                return OCRTextResult(
                    text=g_robux,
                    confidence=self._geom_confidence(r_confs),
                    char_confidences=r_confs,
                    hypotheses=[(g_robux, 1.0)],
                )

            robux_cands = self._beam_search_robux(raw_probs, beam_width=8)
            if robux_cands:
                best_txt, _, best_confs = robux_cands[0]
                return OCRTextResult(
                    text=best_txt,
                    confidence=self._geom_confidence(best_confs),
                    char_confidences=best_confs,
                    hypotheses=[(t, p) for t, p, _ in robux_cands],
                )

        trie = getattr(self, "_trie", None)
        if not masked_robux and beam_enabled:
            # Fast greedy decode + exact path log-prob
            pred_ids = np.argmax(raw_probs, axis=-1)
            prev = 0
            g_chars: list[str] = []
            g_confs: list[float] = []
            g_log_prob = 0.0
            for t, tid_raw in enumerate(pred_ids):
                tid = int(tid_raw)
                g_log_prob += math.log(max(float(raw_probs[t, tid]), 1e-12))
                if tid != 0 and tid != prev and tid < len(self.vocab):
                    g_chars.append(self.vocab[tid])
                    g_confs.append(float(raw_probs[t, tid]))
                prev = tid
            g_text = "".join(g_chars).strip()
            g_geom = self._geom_confidence(g_confs)

            # Fastpath exact catalog matches or uniformly crisp greedy outputs
            in_exact = trie is not None and g_text.lower() in trie.exact_lower
            min_char_conf = min(g_confs) if g_confs else 0.0
            if (in_exact and min_char_conf >= 0.94) or (
                len(g_text) >= 4 and (in_exact or (g_geom >= 0.90 and min_char_conf >= 0.80))
            ):
                return OCRTextResult(
                    text=g_text,
                    confidence=g_geom,
                    char_confidences=g_confs,
                    hypotheses=[(g_text, 1.0)],
                )

            trie_cands = (
                self._beam_search_text(raw_probs, trie=trie, beam_width=6)
                if trie is not None
                else []
            )

            if g_text:
                best_txt = g_text
                best_confs = g_confs
                # Promote Trie decode ONLY when likelihood is nearly identical (>= exp(-0.6))
                if trie_cands:
                    trie_sc, trie_txt, trie_confs = trie_cands[0]
                    if (
                        trie_sc >= g_log_prob - 0.6
                        and len(trie_txt) >= max(3, int(0.85 * len(g_text)))
                        and not (g_text.endswith(".") and not trie_txt.endswith("."))
                    ):
                        best_txt = trie_txt
                        best_confs = trie_confs

                hyps: list[tuple[str, float]] = [(best_txt, 1.0)]
                seen_l = {best_txt.lower()}
                top_ref = max(g_log_prob, trie_cands[0][0] if trie_cands else g_log_prob)
                cand_pool = ([(-0.05, g_text, g_confs)] if g_text.lower() not in seen_l else []) + trie_cands[:3]
                for sc, txt, _ in cand_pool:
                    k = txt.lower()
                    if k in seen_l or len(txt) < 3:
                        continue
                    rel = 0.95 if sc == -0.05 else float(math.exp(max(-12.0, min(0.0, sc - top_ref))))
                    if rel >= 0.25:
                        seen_l.add(k)
                        hyps.append((txt, rel))
                    if len(hyps) >= 3:
                        break
                return OCRTextResult(
                    text=best_txt,
                    confidence=self._geom_confidence(best_confs),
                    char_confidences=best_confs,
                    hypotheses=hyps,
                )
            elif trie_cands:
                top_sc, best_txt, best_confs = trie_cands[0]
                return OCRTextResult(
                    text=best_txt,
                    confidence=self._geom_confidence(best_confs),
                    char_confidences=best_confs,
                    hypotheses=[(t, float(math.exp(max(-12.0, sc - top_sc)))) for sc, t, _ in trie_cands[:3]],
                )

        if masked_robux:
            vocab_dim = raw_probs.shape[-1]
            mask = self.robux_allowed_mask[:vocab_dim]
            selection_scores = np.where(mask[None, :], raw_probs, -1.0)
            pred_ids = np.argmax(selection_scores, axis=-1)
        else:
            pred_ids = np.argmax(raw_probs, axis=-1)

        prev = 0
        chars: list[str] = []
        char_confs: list[float] = []
        for t, tid_raw in enumerate(pred_ids):
            tid = int(tid_raw)
            if tid != 0 and tid != prev and tid < len(self.vocab):
                chars.append(self.vocab[tid])
                char_confs.append(float(raw_probs[t, tid]))
            prev = tid

        text = "".join(chars).strip()
        geom_conf = self._geom_confidence(char_confs)
        return OCRTextResult(
            text=text,
            confidence=geom_conf,
            char_confidences=char_confs,
            hypotheses=[(text, 1.0)] if text else [],
        )

    def recognize_batch(
        self,
        item_name_crops: list[np.ndarray],
        robux_value_crops: list[np.ndarray],
    ) -> tuple[list[OCRTextResult], list[OCRTextResult]]:
        """Recognize item names (splitting multi-line boxes) and Robux digits in one bucketed pass."""
        all_strips: list[np.ndarray] = []
        item_strip_spans: list[tuple[int, int]] = []
        robux_indices: list[int] = []

        for crop in item_name_crops:
            if crop.size == 0 or crop.shape[0] <= 0 or crop.shape[1] <= 0:
                item_strip_spans.append((0, 0))
                continue
            strips = _split_multiline_crop(crop)
            start = len(all_strips)
            all_strips.extend(strips)
            item_strip_spans.append((start, len(all_strips)))

        for crop in robux_value_crops:
            if crop.size == 0 or crop.shape[0] <= 0 or crop.shape[1] <= 0:
                robux_indices.append(-1)
                continue
            robux_indices.append(len(all_strips))
            all_strips.append(crop)

        if not all_strips:
            empty_items = [OCRTextResult("", 0.0, []) for _ in item_name_crops]
            empty_robux = [OCRTextResult("", 0.0, []) for _ in robux_value_crops]
            return empty_items, empty_robux

        raw_preds = self._run_bucketed_inference(all_strips)

        item_results: list[OCRTextResult] = []
        fallback_jobs: list[tuple[int, int, int]] = []  # (item_idx, start, end)
        fallback_strips: list[np.ndarray] = []
        trie = getattr(self, "_trie", None)
        for item_idx, (start, end) in enumerate(item_strip_spans):
            if end <= start:
                item_results.append(OCRTextResult("", 0.0, []))
                continue
            n_lines = end - start
            if n_lines == 1:
                res = self._decode_ctc(raw_preds[start], masked_robux=False)
            elif n_lines == 2 and getattr(self, "use_beam_search", False) and trie is not None:
                res = self._decode_multiline_joint([raw_preds[start], raw_preds[start + 1]])
            else:
                line_res = [self._decode_ctc(raw_preds[idx], masked_robux=False) for idx in range(start, end)]
                if len(line_res) == 3 and getattr(self, "use_beam_search", False) and trie is not None:
                    last_txt = line_res[-1].text
                    if sum(1 for c in last_txt if c.isdigit()) >= 2:
                        res = self._decode_multiline_joint([raw_preds[start], raw_preds[start + 1]])
                    else:
                        res = self._combine_line_results(line_res)
                else:
                    res = self._combine_line_results(line_res)
            item_results.append(res)

            # Adaptive split-seam fallback on uncertain crops or wide mis-split single-line crops
            in_trie = trie is not None and res.text.lower() in trie.exact_lower
            if item_idx < len(item_name_crops) and not in_trie and 0.20 <= res.confidence < 0.90:
                crop = item_name_crops[item_idx]
                ch, cw = crop.shape[:2]
                if n_lines >= 2 and (
                    len(res.text) < 4
                    or res.confidence < 0.52
                    or (cw / float(max(1, ch))) >= 3.5
                ):
                    fb_s = len(fallback_strips)
                    fallback_strips.append(crop)
                    fallback_jobs.append((item_idx, fb_s, fb_s + 1))
                elif n_lines == 1 and res.confidence < 0.60 and ch >= 26 and (cw / float(max(1, ch))) <= 5.5:
                    mid = ch // 2
                    fb_s = len(fallback_strips)
                    fallback_strips.append(crop[: min(ch, mid + 2), :])
                    fallback_strips.append(crop[max(0, mid - 2) :, :])
                    fallback_jobs.append((item_idx, fb_s, fb_s + 2))

        if fallback_strips:
            fb_preds = self._run_bucketed_inference(fallback_strips)
            for item_idx, fb_s, fb_e in fallback_jobs:
                if fb_e - fb_s == 2:
                    cand = self._decode_multiline_joint([fb_preds[fb_s], fb_preds[fb_s + 1]])
                else:
                    cand = self._decode_ctc(fb_preds[fb_s], masked_robux=False)
                cur = item_results[item_idx]
                cand_exact = trie is not None and cand.text.lower() in trie.exact_lower
                cur_exact = trie is not None and cur.text.lower() in trie.exact_lower
                if (cand_exact and not cur_exact and cand.confidence >= 0.55) or (
                    cand_exact == cur_exact and cand.confidence > cur.confidence + 0.05 and len(cand.text) >= len(cur.text)
                ):
                    item_results[item_idx] = cand

        robux_results: list[OCRTextResult] = []
        for idx in robux_indices:
            if idx < 0:
                robux_results.append(OCRTextResult("", 0.0, []))
                continue
            robux_results.append(self._decode_ctc(raw_preds[idx], masked_robux=True))

        return item_results, robux_results

    @staticmethod
    def parse_robux_int(raw_text: str) -> int:
        digits = "".join(ch for ch in raw_text if ch.isdigit())
        return int(digits) if digits else 0
