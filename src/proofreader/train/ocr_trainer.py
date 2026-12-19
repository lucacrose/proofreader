"""Domain Roblox Builder Sans STR training, QAT fine-tuning, and ONNX FP16/INT8 export."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterable, Optional
import unicodedata

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization.fake_quantize import FakeQuantize
from torch.ao.quantization.observer import (
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
)
from torch.utils.data import DataLoader, Dataset, Sampler

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from proofreader.config import OCR_INPUT_HEIGHT, OCR_MAX_WIDTH, OCR_MIN_WIDTH
from proofreader.pipeline.ocr import _load_vocab, _maybe_stretch_contrast


def normalize_ocr_label(text: str, char_to_id: dict[str, int]) -> str:
    """Fold diacritics cleanly to ASCII and keep characters represented in vocab."""
    folded = (
        unicodedata.normalize("NFKD", str(text))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    cleaned = " ".join(folded.strip().split())
    return "".join(ch for ch in cleaned if ch in char_to_id)


def encode_ocr_label(text: str, char_to_id: dict[str, int]) -> list[int]:
    return [char_to_id[ch] for ch in normalize_ocr_label(text, char_to_id)]


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold BatchNorm2d into a Conv2d with bias for QAT and clean ONNX inference."""
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        w = conv.weight.detach().clone()
        b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device)
        gamma = bn.weight.detach()
        beta = bn.bias.detach()
        mean = bn.running_mean.detach()
        var = bn.running_var.detach()
        inv_std = torch.rsqrt(var + bn.eps)
        scale = gamma * inv_std
        fused.weight.copy_(w * scale.view(-1, 1, 1, 1))
        fused.bias.copy_((b - mean) * scale + beta)
    return fused


def _make_act_fq() -> FakeQuantize:
    return FakeQuantize(
        observer=MovingAverageMinMaxObserver,
        quant_min=0,
        quant_max=255,
        dtype=torch.quint8,
        qscheme=torch.per_tensor_affine,
    )


def _make_signed_act_fq() -> FakeQuantize:
    return FakeQuantize(
        observer=MovingAverageMinMaxObserver,
        quant_min=0,
        quant_max=255,
        dtype=torch.quint8,
        qscheme=torch.per_tensor_affine,
    )


def _make_weight_fq() -> FakeQuantize:
    return FakeQuantize(
        observer=MovingAveragePerChannelMinMaxObserver,
        quant_min=-128,
        quant_max=127,
        dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric,
        ch_axis=0,
    )


class QATConv2d(nn.Module):
    """Conv2d + BatchNorm2d wrapper supporting seamless BN folding and weight/act fake-quant."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 1,
        dilation: int | tuple[int, int] = 1,
        with_relu: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(out_ch)
        self.relu: Optional[nn.Module] = nn.ReLU6(inplace=True) if with_relu else None
        self.qat_enabled = False
        self.weight_fq: Optional[FakeQuantize] = None
        self.act_fq: Optional[FakeQuantize] = None

    def fold_and_enable_qat(self) -> None:
        if self.bn is not None:
            self.conv = _fold_conv_bn(self.conv, self.bn).to(self.conv.weight.device)
            self.bn = None
        if self.weight_fq is None:
            self.weight_fq = _make_weight_fq().to(self.conv.weight.device)
        if self.act_fq is None:
            self.act_fq = _make_act_fq().to(self.conv.weight.device)
        self.qat_enabled = True

    def disable_qat(self) -> None:
        if self.bn is not None:
            self.conv = _fold_conv_bn(self.conv, self.bn).to(self.conv.weight.device)
            self.bn = None
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled and self.weight_fq is not None:
            w = self.weight_fq(self.conv.weight)
            out = F.conv2d(
                x,
                w,
                self.conv.bias,
                stride=self.conv.stride,
                padding=self.conv.padding,
                dilation=self.conv.dilation,
                groups=self.conv.groups,
            )
        else:
            out = self.conv(x)
            if self.bn is not None:
                out = self.bn(out)
        if self.relu is not None:
            out = self.relu(out)
        if self.qat_enabled and self.act_fq is not None and self.relu is not None:
            out = self.act_fq(out)
        return out


class _ResBlock(nn.Module):
    """INT8-friendly residual block using pure Conv+BN+ReLU."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int | tuple[int, int] = 1,
    ):
        super().__init__()
        self.conv1 = QATConv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, with_relu=True)
        self.conv2 = QATConv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, with_relu=False)
        self.shortcut: nn.Module = (
            QATConv2d(in_ch, out_ch, kernel_size=1, stride=stride, padding=0, with_relu=False)
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )
        self.act = nn.ReLU6(inplace=True)
        self.qat_act_fq: Optional[FakeQuantize] = None
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        out = self.act(out + self.shortcut(x))
        if self.qat_enabled and self.qat_act_fq is not None:
            out = self.qat_act_fq(out)
        return out


class _HorizonBlock(nn.Module):
    """Wide horizontal bottleneck Conv2d context block (shape B, C, 1, T)."""

    def __init__(self, channels: int, mid_channels: int = 128, dilation: int = 1):
        super().__init__()
        pad = 3 * dilation
        self.c1 = QATConv2d(channels, mid_channels, kernel_size=1, stride=1, padding=0, with_relu=True)
        self.c2 = QATConv2d(
            mid_channels,
            mid_channels,
            kernel_size=(1, 7),
            stride=1,
            padding=(0, pad),
            dilation=(1, dilation),
            with_relu=True,
        )
        self.c3 = QATConv2d(mid_channels, channels, kernel_size=1, stride=1, padding=0, with_relu=False)
        self.act = nn.ReLU6(inplace=True)
        self.qat_act_fq: Optional[FakeQuantize] = None
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.c3(self.c2(self.c1(x)))
        out = self.act(x + out)
        if self.qat_enabled and self.qat_act_fq is not None:
            out = self.qat_act_fq(out)
        return out


class _BNMHSA(nn.Module):
    """Multi-head self-attention along width with BatchNorm2d residuals (zero LayerNorm Casts in FP16)."""

    def __init__(self, dim: int = 256, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = QATConv2d(dim, dim * 3, kernel_size=1, stride=1, padding=0, with_relu=False)
        self.proj = QATConv2d(dim, dim, kernel_size=1, stride=1, padding=0, with_relu=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.ffn1 = QATConv2d(dim, dim * 2, kernel_size=1, stride=1, padding=0, with_relu=True)
        self.ffn2 = QATConv2d(dim * 2, dim, kernel_size=1, stride=1, padding=0, with_relu=False)
        self.bn2 = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, t = x.shape
        qkv = self.qkv(x).squeeze(2).transpose(1, 2)
        qkv = qkv.reshape(b, t, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, c).transpose(1, 2).unsqueeze(2)
        x = self.bn1(x + self.proj(out))
        x = self.bn2(x + self.ffn2(self.ffn1(x)))
        return x


class RobloxConvSTR(nn.Module):
    """Compact Conv+ReLU6(+SVTR Attention) domain STR network (H=48 -> stride W/2 -> T x V logits)."""

    def __init__(self, vocab_size: int = 97, dropout: float = 0.05, use_svtr: bool = True):
        super().__init__()
        self.vocab_size = vocab_size
        self.use_svtr = use_svtr
        self.stem = QATConv2d(3, 48, kernel_size=3, stride=2, padding=1, with_relu=True)
        self.stage1 = nn.Sequential(
            _ResBlock(48, 64, stride=(2, 1)),
            _ResBlock(64, 64, stride=1),
        )
        self.stage2 = nn.Sequential(
            _ResBlock(64, 128, stride=(2, 1)),
            _ResBlock(128, 128, stride=1),
            _ResBlock(128, 128, stride=1),
        )
        self.stage3 = nn.Sequential(
            _ResBlock(128, 192, stride=(2, 1)),
            _ResBlock(192, 192, stride=1),
            _ResBlock(192, 192, stride=1),
        )
        self.collapse = QATConv2d(192, 256, kernel_size=(3, 1), stride=1, padding=0, with_relu=True)
        if use_svtr:
            self.context = nn.Sequential(
                _HorizonBlock(256, mid_channels=128, dilation=1),
                _HorizonBlock(256, mid_channels=128, dilation=2),
                _BNMHSA(256, num_heads=4),
                _HorizonBlock(256, mid_channels=128, dilation=2),
                _BNMHSA(256, num_heads=4),
            )
        else:
            self.context = nn.Sequential(
                _HorizonBlock(256, mid_channels=128, dilation=1),
                _HorizonBlock(256, mid_channels=128, dilation=2),
                _HorizonBlock(256, mid_channels=128, dilation=4),
                _HorizonBlock(256, mid_channels=128, dilation=4),
            )
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Conv2d(256, vocab_size, kernel_size=1, stride=1, padding=0, bias=True)
        self.input_fq: Optional[FakeQuantize] = None
        self.head_w_fq: Optional[FakeQuantize] = None
        self.qat_enabled = False

    def enable_qat(self) -> None:
        device = next(self.parameters()).device
        if self.input_fq is None:
            self.input_fq = _make_signed_act_fq().to(device)
        if self.head_w_fq is None:
            self.head_w_fq = _make_weight_fq().to(device)
        self.qat_enabled = True
        for mod in self.modules():
            if isinstance(mod, QATConv2d):
                mod.fold_and_enable_qat()
            elif isinstance(mod, (_ResBlock, _HorizonBlock)):
                if mod.qat_act_fq is None:
                    mod.qat_act_fq = _make_act_fq().to(device)
                mod.qat_enabled = True
            elif isinstance(mod, _BNMHSA):
                mod.bn1.eval()
                mod.bn2.eval()

    def export_clean_copy(self) -> "RobloxConvSTR":
        """Return a pure-inference FP32 copy with all BatchNorm & QAT observers cleanly folded."""
        clean = copy.deepcopy(self).cpu().eval()
        clean.qat_enabled = False
        clean.input_fq = None
        clean.head_w_fq = None
        for mod in clean.modules():
            if isinstance(mod, QATConv2d):
                mod.disable_qat()
                mod.weight_fq = None
                mod.act_fq = None
            elif isinstance(mod, (_ResBlock, _HorizonBlock)):
                mod.qat_enabled = False
                mod.qat_act_fq = None
        return clean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled and self.input_fq is not None:
            x = self.input_fq(x)
        feat = self.stem(x)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.collapse(feat)
        feat = self.context(feat)
        feat = self.drop(feat)
        if self.qat_enabled and self.head_w_fq is not None:
            logits = F.conv2d(feat, self.head_w_fq(self.head.weight), self.head.bias)
        else:
            logits = self.head(feat)
        return logits.squeeze(2).permute(0, 2, 1)


def _pad_and_resize_strip(crop_bgr: np.ndarray, bucket_w: int, stretch: bool = True) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    safe_h = max(1, h)
    safe_w = max(1, w)
    img = _maybe_stretch_contrast(crop_bgr) if stretch else crop_bgr
    target_w = int(round(safe_w * (OCR_INPUT_HEIGHT / float(safe_h))))
    target_w = max(OCR_MIN_WIDTH, min(bucket_w, target_w))
    interp = cv2.INTER_CUBIC if safe_h < OCR_INPUT_HEIGHT else cv2.INTER_AREA
    resized = cv2.resize(img, (target_w, OCR_INPUT_HEIGHT), interpolation=interp)
    pad_r = bucket_w - target_w
    if pad_r > 0:
        edge_rows = min(2, resized.shape[0])
        band = np.concatenate([resized[:edge_rows], resized[-edge_rows:]], axis=0)
        pad_color = tuple(int(v) for v in np.median(band.reshape(-1, 3), axis=0))
        resized = cv2.copyMakeBorder(resized, 0, 0, 0, pad_r, cv2.BORDER_CONSTANT, value=pad_color)
    return resized


def _load_background_patches(bg_dir: Optional[Path], max_bgs: int = 120) -> list[np.ndarray]:
    if bg_dir is None or not bg_dir.exists():
        return []
    patches: list[np.ndarray] = []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(p for p in bg_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    for p in files[:max_bgs]:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        # Downscale large backgrounds to 640px max side so cropping 48x320 strips is fast and diverse
        h, w = img.shape[:2]
        if max(h, w) > 640:
            s = 640.0 / float(max(h, w))
            img = cv2.resize(img, (max(64, int(round(w * s))), max(64, int(round(h * s)))), interpolation=cv2.INTER_AREA)
        if img.shape[0] >= 56 and img.shape[1] >= 120:
            patches.append(img)
    return patches


def _composite_textured_bg(img: np.ndarray, bg_patches: list[np.ndarray], rng: random.Random) -> np.ndarray:
    """Blend synthetic solid-bg glyphs onto semi-transparent photo/gradient textures."""
    h, w = img.shape[:2]
    edge_rows = min(2, h)
    border = np.concatenate([img[:edge_rows], img[-edge_rows:]], axis=0).reshape(-1, 3)
    bg0 = np.median(border, axis=0).astype(np.float32)
    img_f = img.astype(np.float32)
    diff = np.linalg.norm(img_f - bg0.reshape(1, 1, 3), axis=2)
    max_d = float(np.percentile(diff, 99.5))
    if max_d < 15.0:
        return img
    fg_alpha = np.clip((diff - 8.0) / max(16.0, max_d - 8.0), 0.0, 1.0)[..., None]

    patch_src = rng.choice(bg_patches)
    ph, pw = patch_src.shape[:2]
    if ph < h or pw < w:
        bg_patch = cv2.resize(patch_src, (max(w, pw), max(h, ph)), interpolation=cv2.INTER_LINEAR)
    else:
        bg_patch = patch_src
    y0 = rng.randint(0, bg_patch.shape[0] - h)
    x0 = rng.randint(0, bg_patch.shape[1] - w)
    crop_bg = bg_patch[y0 : y0 + h, x0 : x0 + w].astype(np.float32)

    # Semi-transparent Roblox panel color over real background photo + subtle gradient seam
    opacity = rng.uniform(0.20, 0.85)
    card_bg = opacity * bg0.reshape(1, 1, 3) + (1.0 - opacity) * crop_bg
    if rng.random() < 0.30:
        # Occasional sharp vertical/diagonal light/dark panel seam inside strip
        cut_x = rng.randint(max(2, w // 4), max(3, (3 * w) // 4))
        shift = rng.uniform(-55.0, 55.0)
        card_bg[:, cut_x:] = np.clip(card_bg[:, cut_x:] + shift, 0.0, 255.0)

    blended = (1.0 - fg_alpha) * card_bg + fg_alpha * img_f
    return np.clip(blended, 0, 255).astype(np.uint8)


def _augment_ocr_crop(
    img: np.ndarray,
    rng: random.Random,
    bg_patches: Optional[list[np.ndarray]] = None,
    source: str = "synth",
) -> np.ndarray:
    out = img
    if source == "synth" and bg_patches and rng.random() < 0.48:
        out = _composite_textured_bg(out, bg_patches, rng)
    h, w = out.shape[:2]
    if rng.random() < 0.30 and w > 38 and h > 14:
        dx1 = rng.randint(0, min(2, max(0, w // 16)))
        dx2 = rng.randint(0, min(2, max(0, w // 16)))
        dy1 = rng.randint(0, min(2, max(0, h // 10)))
        dy2 = rng.randint(0, min(2, max(0, h // 10)))
        if (w - dx1 - dx2) >= 12 and (h - dy1 - dy2) >= 10:
            out = out[dy1 : h - dy2, dx1 : w - dx2]

    if rng.random() < 0.28:
        scale = rng.uniform(0.48, 0.90)
        nh, nw = max(8, int(round(out.shape[0] * scale))), max(8, int(round(out.shape[1] * scale)))
        small = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)

    if rng.random() < 0.20:
        sigma = rng.uniform(0.4, 0.95)
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=sigma, sigmaY=sigma)

    if rng.random() < 0.60:
        alpha = rng.uniform(0.55, 1.30)
        beta = rng.uniform(-28.0, 28.0)
        arr = out.astype(np.float32) * alpha + beta
        if rng.random() < 0.40:
            tint = np.array(
                [rng.uniform(0.84, 1.16), rng.uniform(0.84, 1.16), rng.uniform(0.84, 1.16)],
                dtype=np.float32,
            )
            arr = arr * tint
        out = np.clip(arr, 0, 255).astype(np.uint8)

    if rng.random() < 0.28:
        q = rng.randint(42, 88)
        ok, enc = cv2.imencode(".webp", out, [int(cv2.IMWRITE_WEBP_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    elif rng.random() < 0.55:
        q = rng.randint(38, 92)
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec

    if rng.random() < 0.30:
        noise = np.random.normal(0.0, rng.uniform(0.4, 2.5), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


class OCRStripDataset(Dataset):
    """Dataset of domain strips yielding normalized NCHW tensors + CTC target ids."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        vocab_path: Path,
        *,
        is_train: bool = True,
        max_width: int = OCR_MAX_WIDTH,
        bg_dir: Optional[Path] = None,
        seed: int = 42,
    ):
        self.vocab = _load_vocab(vocab_path)
        self.char_to_id = {ch: idx for idx, ch in enumerate(self.vocab) if idx > 0}
        self.is_train = is_train
        self.max_width = max_width
        self.bg_patches = _load_background_patches(bg_dir) if is_train else []
        self.rng = random.Random(seed)
        self.records: list[dict[str, Any]] = []
        for rec in records:
            enc = encode_ocr_label(rec["label"], self.char_to_id)
            if enc:
                self.records.append({**rec, "_targets": enc})

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        rec = self.records[idx]
        img = cv2.imread(rec["path"], cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((48, 64, 3), dtype=np.uint8)
        if self.is_train:
            img = _augment_ocr_crop(
                img,
                self.rng,
                bg_patches=self.bg_patches,
                source=str(rec.get("source", "synth")),
            )

        h, w = img.shape[:2]
        safe_h = max(1, h)
        safe_w = max(1, w)
        enhanced = _maybe_stretch_contrast(img)
        target_w = int(round(safe_w * (OCR_INPUT_HEIGHT / float(safe_h))))
        target_w = max(OCR_MIN_WIDTH, min(self.max_width, target_w))
        interp = cv2.INTER_CUBIC if safe_h < OCR_INPUT_HEIGHT else cv2.INTER_AREA
        resized = cv2.resize(enhanced, (target_w, OCR_INPUT_HEIGHT), interpolation=interp)

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        edge_rows = min(2, rgb.shape[0])
        band = np.concatenate([rgb[:edge_rows], rgb[-edge_rows:]], axis=0)
        pad_rgb = np.median(band.reshape(-1, 3), axis=0).astype(np.float32)

        ten = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
        ten = (ten - 0.5) / 0.5
        pad_ten = torch.from_numpy(((pad_rgb / 255.0) - 0.5) / 0.5)
        targets = rec["_targets"]
        # Ensure target length fits within CTC input_lengths (max_steps = target_w // 2)
        max_steps = max(1, target_w // 2)
        if len(targets) > max_steps:
            targets = targets[:max_steps]
        return ten, torch.tensor(targets, dtype=torch.long), target_w, pad_ten


class WidthBucketBatchSampler(Sampler[list[int]]):
    """Groups similar-width strips together so CTC batches have minimal padding overhead."""

    def __init__(self, widths: list[int], batch_size: int, seed: int = 42):
        self.widths = widths
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    def __iter__(self):
        jittered = sorted(
            range(len(self.widths)),
            key=lambda i: self.widths[i] + self.rng.randint(-16, 16),
        )
        batches = [
            jittered[s : s + self.batch_size]
            for s in range(0, len(jittered), self.batch_size)
        ]
        self.rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return (len(self.widths) + self.batch_size - 1) // self.batch_size


def collate_ocr_batch(batch: list[tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]]):
    max_w = max(item[2] for item in batch)
    bucket_w = int(math.ceil(max_w / 8.0) * 8)
    bsz = len(batch)
    imgs = torch.empty((bsz, 3, OCR_INPUT_HEIGHT, bucket_w), dtype=torch.float32)
    input_lengths = torch.empty((bsz,), dtype=torch.long)
    targets_cat = torch.cat([item[1] for item in batch], dim=0)
    target_lengths = torch.tensor([len(item[1]) for item in batch], dtype=torch.long)

    total_t = bucket_w // 2
    for i, (ten, _tgt, tw, pad_rgb) in enumerate(batch):
        imgs[i, :, :, :tw] = ten
        if tw < bucket_w:
            imgs[i, :, :, tw:] = pad_rgb.view(3, 1, 1)
        input_lengths[i] = max(1, int(math.ceil(total_t * (tw / float(bucket_w)))))

    return imgs, targets_cat, input_lengths, target_lengths


def _greedy_decode_batch(logits: np.ndarray, input_lengths: np.ndarray, vocab: list[str]) -> list[str]:
    pred_ids = np.argmax(logits, axis=-1)
    out: list[str] = []
    for row_ids, t_len in zip(pred_ids, input_lengths):
        prev = 0
        chars: list[str] = []
        for tid_raw in row_ids[: int(t_len)]:
            tid = int(tid_raw)
            if tid != 0 and tid != prev and tid < len(vocab):
                chars.append(vocab[tid])
            prev = tid
        out.append("".join(chars).strip())
    return out


def _estimate_target_widths(records: list[dict[str, Any]]) -> list[int]:
    cache: dict[str, int] = {}
    widths: list[int] = []
    for rec in records:
        p = rec["path"]
        tw = cache.get(p)
        if tw is None:
            try:
                with Image.open(p) as im:
                    w, h = im.size
                raw_tw = int(round(max(1, w) * (OCR_INPUT_HEIGHT / float(max(1, h)))))
                tw = max(OCR_MIN_WIDTH, min(OCR_MAX_WIDTH, raw_tw))
            except Exception:
                tw = 96
            cache[p] = tw
        widths.append(tw)
    return widths


@torch.inference_mode()
def evaluate_strip_records(
    model: nn.Module,
    records: list[dict[str, Any]],
    vocab_path: Path,
    device: torch.device,
    *,
    is_robux: bool = False,
) -> dict[str, float]:
    model.eval()
    ds = OCRStripDataset(records, vocab_path, is_train=False)
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_ocr_batch)
    vocab = ds.vocab

    exact = 0
    total = 0
    total_edits = 0
    total_chars = 0
    idx_ptr = 0
    for imgs, _tgts, in_lens, _tgt_lens in loader:
        imgs = imgs.to(device)
        logits = model(imgs).cpu().numpy()
        preds = _greedy_decode_batch(logits, in_lens.numpy(), vocab)
        for pred in preds:
            gt = normalize_ocr_label(records[idx_ptr]["label"], ds.char_to_id)
            idx_ptr += 1
            total += 1
            if is_robux:
                p_digits = "".join(c for c in pred if c.isdigit())
                g_digits = "".join(c for c in gt if c.isdigit())
                if (int(p_digits) if p_digits else 0) == (int(g_digits) if g_digits else 0):
                    exact += 1
            else:
                if pred.lower() == gt.lower():
                    exact += 1
            # Quick Levenshtein for CER
            a, b = pred.lower(), gt.lower()
            prev_row = list(range(len(b) + 1))
            for i, ca in enumerate(a, start=1):
                cur = [i]
                for j, cb in enumerate(b, start=1):
                    cur.append(min(prev_row[j] + 1, cur[j - 1] + 1, prev_row[j - 1] + (0 if ca == cb else 1)))
                prev_row = cur
            total_edits += prev_row[-1]
            total_chars += max(1, len(b))

    return {
        "exact": float(exact / max(1, total)),
        "cer": float(total_edits / max(1, total_chars)),
        "n": float(total),
    }


def load_ocr_checkpoint(ckpt_path: Path, map_location: str | torch.device = "cpu") -> RobloxConvSTR:
    """Load either standard BN checkpoint or QAT-folded RobloxConvSTR checkpoint cleanly."""
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    vocab_size = int(ckpt.get("vocab_size", 97))
    use_svtr = bool(ckpt.get("use_svtr", False))
    model = RobloxConvSTR(vocab_size=vocab_size, dropout=0.0, use_svtr=use_svtr)
    if ckpt.get("folded", False):
        for mod in model.modules():
            if isinstance(mod, QATConv2d):
                mod.disable_qat()
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def export_ocr_onnx(model: RobloxConvSTR, out_fp32: Path) -> Path:
    """Export trained RobloxConvSTR cleanly with folded BN and dynamic batch/width axes."""
    out_fp32.parent.mkdir(parents=True, exist_ok=True)
    clean_model = model.export_clean_copy()
    dummy = torch.randn(1, 3, OCR_INPUT_HEIGHT, 160, dtype=torch.float32)
    torch.onnx.export(
        clean_model,
        (dummy,),
        str(out_fp32),
        input_names=["x"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
        dynamic_axes={
            "x": {0: "batch", 3: "width"},
            "logits": {0: "batch", 1: "time"},
        },
    )
    try:
        import onnxslim

        onnx.save(onnxslim.slim(str(out_fp32)), str(out_fp32))
    except Exception:
        pass
    return out_fp32


class _OCRCalibReader(CalibrationDataReader):
    def __init__(self, tensors: list[np.ndarray]):
        self.tensors = tensors
        self._idx = 0

    def get_next(self) -> Optional[dict[str, np.ndarray]]:
        if self._idx >= len(self.tensors):
            return None
        val = self.tensors[self._idx]
        self._idx += 1
        return {"x": val}

    def rewind(self) -> None:
        self._idx = 0


def quantize_ocr_int8(
    fp32_path: Path,
    int8_path: Path,
    calib_strip_paths: Iterable[Path],
    *,
    max_samples: int = 512,
) -> Path:
    """Static QOperator INT8 quantization for domain RobloxConvSTR CPU deployment."""
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: list[np.ndarray] = []
    for p in calib_strip_paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        padded = _pad_and_resize_strip(img, bucket_w=192)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        nchw = np.transpose((rgb.astype(np.float32) / 255.0 - 0.5) / 0.5, (2, 0, 1))
        tensors.append(np.ascontiguousarray(nchw[np.newaxis, ...]))
        if len(tensors) >= max_samples:
            break

    if not tensors:
        tensors = [np.zeros((1, 3, OCR_INPUT_HEIGHT, 192), dtype=np.float32)]

    model = onnx.load(str(fp32_path))
    exclude_head = [
        node.name
        for node in model.graph.node
        if node.name and "head" in node.name.lower()
    ]
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=_OCRCalibReader(tensors),
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=exclude_head,
        per_channel=True,
    )
    return int8_path


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    with torch.no_grad():
        for e_param, p in zip(ema_model.parameters(), model.parameters()):
            e_param.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for e_buf, b in zip(ema_model.buffers(), model.buffers()):
            if e_buf.dtype.is_floating_point:
                e_buf.copy_(b.detach())
            else:
                e_buf.copy_(b)


def train_domain_ocr(
    *,
    train_manifest: Path,
    val_robux_manifest: Path,
    val_item_manifest: Path,
    vocab_path: Path,
    out_ckpt: Path,
    out_qat_ckpt: Optional[Path] = None,
    resume_ckpt: Optional[Path] = None,
    bg_dir: Optional[Path] = None,
    epochs: int = 24,
    qat_epochs: int = 6,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    qat_lr: float = 3e-4,
    dropout: float = 0.05,
    use_svtr: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = _load_vocab(vocab_path)
    train_recs = [json.loads(ln) for ln in train_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rbx = [json.loads(ln) for ln in val_robux_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_itm = [json.loads(ln) for ln in val_item_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]

    train_ds = OCRStripDataset(train_recs, vocab_path, is_train=True, bg_dir=bg_dir, seed=seed)
    widths = _estimate_target_widths(train_ds.records)
    batch_sampler = WidthBucketBatchSampler(widths, batch_size=batch_size, seed=seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        collate_fn=collate_ocr_batch,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
    )

    model = RobloxConvSTR(vocab_size=len(vocab), dropout=dropout, use_svtr=use_svtr).to(device)
    if resume_ckpt is not None and resume_ckpt.exists():
        res_data = torch.load(resume_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(res_data["model_state"])
        print(f"Resumed RobloxConvSTR weights from {resume_ckpt}", flush=True)
    ema_model = copy.deepcopy(model).to(device).eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.12,
    )
    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    use_amp = device.type == "cuda"

    best_score = -1.0
    history: list[dict[str, Any]] = []
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        steps = 0
        for imgs, targets, in_lens, tgt_lens in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            in_lens = in_lens.to(device, non_blocking=True)
            tgt_lens = tgt_lens.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(imgs)  # (B, T, V)
                log_probs = F.log_softmax(logits.float(), dim=-1).permute(1, 0, 2)
                loss = ctc_loss_fn(log_probs, targets, in_lens, tgt_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            _update_ema(ema_model, model, decay=0.998)
            total_loss += float(loss.item())
            steps += 1

        epoch_s = time.perf_counter() - t0
        if epoch % 2 == 0 or epoch == epochs:
            rbx_m = evaluate_strip_records(ema_model, val_rbx, vocab_path, device, is_robux=True)
            itm_m = evaluate_strip_records(ema_model, val_itm, vocab_path, device, is_robux=False)
            comb = 0.55 * rbx_m["exact"] + 0.45 * itm_m["exact"]
            rec_log = {
                "epoch": epoch,
                "loss": round(total_loss / max(1, steps), 4),
                "rbx_exact": round(rbx_m["exact"], 4),
                "itm_exact": round(itm_m["exact"], 4),
                "itm_cer": round(itm_m["cer"], 4),
                "sec": round(epoch_s, 1),
            }
            history.append(rec_log)
            print(f"[Ep {epoch:2d}/{epochs}] {rec_log}", flush=True)
            epoch_hit = comb > best_score and epoch >= max(2, int(epochs * 0.55))
            if not out_ckpt.exists() or epoch_hit:
                if epoch >= max(2, int(epochs * 0.55)):
                    best_score = comb
                torch.save(
                    {"model_state": ema_model.state_dict(), "vocab_size": len(vocab), "use_svtr": use_svtr, "metrics": rec_log},
                    out_ckpt,
                )
        else:
            print(f"[Ep {epoch:2d}/{epochs}] loss={total_loss/max(1,steps):.4f} sec={epoch_s:.1f}", flush=True)

    # Load best EMA checkpoint before optional QAT fine-tuning
    best_ckpt = torch.load(out_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state"])

    if qat_epochs > 0 and out_qat_ckpt is not None:
        print(f"\nStarting {qat_epochs}-epoch QAT fine-tuning at lr={qat_lr}...", flush=True)
        model.train()
        model.enable_qat()
        qat_opt = torch.optim.AdamW(model.parameters(), lr=qat_lr, weight_decay=5e-5)
        qat_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            qat_opt, T_max=qat_epochs * len(train_loader), eta_min=1e-5
        )
        best_qat = -1.0
        for qe in range(1, qat_epochs + 1):
            t0 = time.perf_counter()
            model.train()
            for mod in model.modules():
                if isinstance(mod, _BNMHSA):
                    mod.bn1.eval()
                    mod.bn2.eval()
            q_loss = 0.0
            q_steps = 0
            for imgs, targets, in_lens, tgt_lens in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                in_lens = in_lens.to(device, non_blocking=True)
                tgt_lens = tgt_lens.to(device, non_blocking=True)
                qat_opt.zero_grad(set_to_none=True)
                # Run QAT in FP32 so PyTorch FakeQuantize observers remain exact
                logits = model(imgs)
                log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
                loss = ctc_loss_fn(log_probs, targets, in_lens, tgt_lens)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                qat_opt.step()
                qat_sched.step()
                q_loss += float(loss.item())
                q_steps += 1
            rbx_q = evaluate_strip_records(model, val_rbx, vocab_path, device, is_robux=True)
            itm_q = evaluate_strip_records(model, val_itm, vocab_path, device, is_robux=False)
            comb_q = 0.55 * rbx_q["exact"] + 0.45 * itm_q["exact"]
            print(
                f"[QAT {qe}/{qat_epochs}] loss={q_loss/max(1,q_steps):.4f} "
                f"rbx={rbx_q['exact']:.4f} itm={itm_q['exact']:.4f} cer={itm_q['cer']:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            if comb_q >= best_qat:
                best_qat = comb_q
                clean_qat = model.export_clean_copy()
                torch.save(
                    {
                        "model_state": clean_qat.state_dict(),
                        "folded": True,
                        "vocab_size": len(vocab),
                        "use_svtr": use_svtr,
                        "metrics": {"rbx_exact": rbx_q["exact"], "itm_exact": itm_q["exact"], "itm_cer": itm_q["cer"]},
                    },
                    out_qat_ckpt,
                )

    return {"best_fp32": best_ckpt["metrics"], "history": history}
