from __future__ import annotations

import argparse
from collections import defaultdict
import io
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.amp import GradScaler, autocast
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from proofreader.train.settings import ASSETS_PATH, DATASET_ROOT, DB_PATH, THUMBNAILS_DIR


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def composite_thumbnail(path: Path, bg_rgb: tuple[int, int, int]) -> Image.Image:
    """Load an item thumbnail PNG and composite alpha cleanly over bg_rgb."""
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (*bg_rgb, 255))
    composited = Image.alpha_composite(bg, img)
    return composited.convert("RGB")


class RandomJPEGCompression:
    """Simulate Discord/social JPEG recompression during training."""

    def __init__(self, quality_min: int = 45, quality_max: int = 92, p: float = 0.35):
        self.quality_min = quality_min
        self.quality_max = quality_max
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        q = random.randint(self.quality_min, self.quality_max)
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class CropDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform: transforms.Compose):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, label


class RandomUIOcclusion:
    """Apply synthetic Roblox hover-tooltip slabs and corner badges during embedder training."""

    def __init__(self, p: float = 0.45):
        self.p = p
        self._colors = (
            (25, 27, 29),
            (35, 37, 39),
            (43, 45, 48),
            (18, 18, 22),
            (255, 255, 255),
            (242, 244, 245),
            (227, 229, 231),
        )

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        arr = np.array(img, dtype=np.float32)
        n_rects = 1 if random.random() < 0.78 else 2
        for _ in range(n_rects):
            bg = np.array(random.choice(self._colors), dtype=np.float32)
            alpha = random.uniform(0.82, 1.0)
            mode = random.choice(("edge_h", "edge_w", "corner", "band"))
            if mode == "edge_h":
                frac = random.uniform(0.22, 0.50)
                if random.random() < 0.5:
                    y1, y2 = 0, max(1, int(round(h * frac)))
                else:
                    y1, y2 = min(h - 1, int(round(h * (1.0 - frac)))), h
                x1, x2 = 0, w
            elif mode == "edge_w":
                frac = random.uniform(0.22, 0.50)
                if random.random() < 0.5:
                    x1, x2 = 0, max(1, int(round(w * frac)))
                else:
                    x1, x2 = min(w - 1, int(round(w * (1.0 - frac)))), w
                y1, y2 = 0, h
            elif mode == "corner":
                fw = random.uniform(0.30, 0.60)
                fh = random.uniform(0.28, 0.55)
                rw, rh = max(2, int(round(w * fw))), max(2, int(round(h * fh)))
                x1 = 0 if random.random() < 0.5 else w - rw
                y1 = 0 if random.random() < 0.5 else h - rh
                x2, y2 = x1 + rw, y1 + rh
            else:
                # Internal tooltip bar covering 22-45% height
                bh = max(2, int(round(h * random.uniform(0.22, 0.45))))
                y1 = random.randint(0, max(0, h - bh))
                y2 = y1 + bh
                x1 = random.randint(0, max(0, w // 5))
                x2 = random.randint(min(w, (4 * w) // 5), w)
            arr[y1:y2, x1:x2] = alpha * bg + (1.0 - alpha) * arr[y1:y2, x1:x2]
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


class MetricEmbedder(nn.Module):
    """Lightweight vision backbone with Linear + BatchNorm + L2-normalized embedding head."""

    def __init__(
        self,
        backbone_name: str,
        embedding_dim: int = 256,
        input_size: int = 224,
        pretrained: bool = True,
        use_gem: bool = False,
    ):
        super().__init__()
        import timm

        self.backbone_name = backbone_name
        self.embedding_dim = embedding_dim
        self.input_size = input_size
        self.use_gem = use_gem
        kwargs: dict[str, Any] = {"pretrained": pretrained, "num_classes": 0}
        if use_gem:
            kwargs["global_pool"] = ""
        self.backbone = timm.create_model(backbone_name, **kwargs)
        with torch.no_grad():
            was_training = self.backbone.training
            self.backbone.eval()
            sample = self.backbone(torch.zeros(1, 3, input_size, input_size))
            in_features = int(sample.shape[1]) if sample.ndim == 4 else int(sample.shape[-1])
            self.backbone.train(was_training)

        self.head = nn.Sequential(
            nn.Linear(in_features, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )

        data_cfg = timm.data.resolve_model_data_config(self.backbone)
        self.mean = tuple(float(x) for x in data_cfg["mean"])
        self.std = tuple(float(x) for x in data_cfg["std"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        if feats.ndim == 4:
            if self.use_gem:
                # RMS/GeM p=2 pooling uses Mul+ReduceMean+Sqrt (zero Pow ops -> <=6 Casts in FP16)
                feats = torch.sqrt((feats * feats).clamp(min=1e-6).mean(dim=(-2, -1)))
            else:
                feats = feats.mean(dim=(-2, -1))
        emb = self.head(feats)
        return F.normalize(emb, p=2, dim=-1)


class SubCenterArcFaceHead(nn.Module):
    """Sub-center ArcFace margin classifier (K sub-centers per class)."""

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 256,
        num_subcenters: int = 2,
        scale: float = 30.0,
        margin: float = 0.30,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.num_subcenters = num_subcenters
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes, num_subcenters, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        # (B, D) x (N*K, D)^T -> (B, N, K) -> max over K -> (B, N)
        cos_all = torch.matmul(embeddings, w_norm.view(-1, self.embedding_dim).t())
        cos_theta = cos_all.view(-1, self.num_classes, self.num_subcenters).max(dim=-1).values
        cos_theta = cos_theta.clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        sin_theta = torch.sqrt((1.0 - cos_theta * cos_theta).clamp(min=1e-12))
        phi = cos_theta * self.cos_m - sin_theta * self.sin_m
        phi = torch.where(cos_theta > self.th, phi, cos_theta - self.mm)

        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(dtype=cos_theta.dtype)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cos_theta)
        logits = logits * self.scale
        return logits, cos_theta


def build_transforms(
    input_size: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    use_occlusion: bool = False,
) -> tuple[transforms.Compose, transforms.Compose]:
    # Note: RandomHorizontalFlip is intentionally omitted because UI/items are asymmetric.
    aug_ops: list[Any] = [
        transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomApply([
            transforms.RandomChoice([
                transforms.Resize((96, 96)),
                transforms.Resize((128, 128)),
            ]),
            transforms.Resize((input_size, input_size)),
        ], p=0.30),
    ]
    if use_occlusion:
        aug_ops.append(RandomUIOcclusion(p=0.45))
    aug_ops.extend([
        RandomJPEGCompression(quality_min=45, quality_max=92, p=0.35),
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 1.5)),
        ], p=0.15),
        transforms.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.92, 1.06)),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_tf = transforms.Compose(aug_ops)

    val_tf = transforms.Compose([
        transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, val_tf


def stratified_split(
    classification_dir: Path,
    catalog_ids: list[int],
    val_fraction: float = 0.10,
    seed: int = 42,
    exclude_stems: set[str] | None = None,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], dict[int, int]]:
    """Perform a stratified per-class split BEFORE applying dataset transforms."""
    rng = random.Random(seed)
    id_to_idx = {item_id: idx for idx, item_id in enumerate(catalog_ids)}
    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []
    excl = exclude_stems or set()

    for item_id in catalog_ids:
        cls_dir = classification_dir / str(item_id)
        if not cls_dir.is_dir():
            continue
        files = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and "_".join(p.stem.split("_")[:2]) not in excl
        )
        if not files:
            continue
        rng.shuffle(files)
        idx = id_to_idx[item_id]
        if len(files) == 1:
            train_samples.append((files[0], idx))
            continue
        n_val = max(1, int(round(len(files) * val_fraction)))
        n_val = min(n_val, len(files) - 1)
        for p in files[:n_val]:
            val_samples.append((p, idx))
        for p in files[n_val:]:
            train_samples.append((p, idx))

    return train_samples, val_samples, id_to_idx


@torch.inference_mode()
def compute_clean_thumbnail_prototypes(
    model: MetricEmbedder,
    catalog_ids: list[int],
    thumbnails_dir: Path,
    val_tf: transforms.Compose,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute dark-bg and light-bg clean thumbnail embeddings for all catalog items."""
    model.eval()
    dark_tensors: list[torch.Tensor] = []
    light_tensors: list[torch.Tensor] = []
    valid_indices: list[int] = []

    for idx, item_id in enumerate(catalog_ids):
        thumb_path = thumbnails_dir / f"{item_id}.png"
        if not thumb_path.exists():
            continue
        dark_img = composite_thumbnail(thumb_path, (35, 37, 39))
        light_img = composite_thumbnail(thumb_path, (255, 255, 255))
        dark_tensors.append(val_tf(dark_img))
        light_tensors.append(val_tf(light_img))
        valid_indices.append(idx)

    dim = model.embedding_dim
    dark_bank = torch.zeros((len(catalog_ids), dim), dtype=torch.float32)
    light_bank = torch.zeros((len(catalog_ids), dim), dtype=torch.float32)

    for start in range(0, len(valid_indices), batch_size):
        end = start + batch_size
        d_batch = torch.stack(dark_tensors[start:end]).to(device)
        l_batch = torch.stack(light_tensors[start:end]).to(device)
        d_emb = model(d_batch).cpu()
        l_emb = model(l_batch).cpu()
        for j, cls_idx in enumerate(valid_indices[start:end]):
            dark_bank[cls_idx] = d_emb[j]
            light_bank[cls_idx] = l_emb[j]

    return dark_bank, light_bank


@torch.inference_mode()
def build_prototype_bank(
    model: MetricEmbedder,
    catalog_ids: list[int],
    thumbnails_dir: Path,
    train_samples: list[tuple[Path, int]],
    val_tf: transforms.Compose,
    device: torch.device,
    thumb_weight: float = 0.20,
    num_workers: int = 4,
    subcenters: int = 2,
) -> np.ndarray:
    """Compute final L2-normalized K-subcenter prototypes (dark/light[/occluded]) for all items."""
    model.eval()
    dark_bank, light_bank = compute_clean_thumbnail_prototypes(
        model, catalog_ids, thumbnails_dir, val_tf, device
    )
    clean_bank = F.normalize(0.5 * dark_bank + 0.5 * light_bank, p=2, dim=-1)
    dim = model.embedding_dim

    # Sub-center 0 = dark UI polarity (< 128 border luminance), sub-center 1 = light UI polarity (>= 128),
    # optional sub-center 2 = partial-occluded center crop view
    polar_sums = torch.zeros((2, len(catalog_ids), dim), dtype=torch.float32)
    polar_counts = torch.zeros((2, len(catalog_ids)), dtype=torch.float32)
    occ_sums = torch.zeros((len(catalog_ids), dim), dtype=torch.float32) if subcenters >= 3 else None
    occ_counts = torch.zeros(len(catalog_ids), dtype=torch.float32) if subcenters >= 3 else None
    all_sums = torch.zeros((len(catalog_ids), dim), dtype=torch.float32)
    all_counts = torch.zeros(len(catalog_ids), dtype=torch.float32)

    mean_t = torch.tensor(model.mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(model.std, dtype=torch.float32).view(1, 3, 1, 1)

    loader = DataLoader(
        CropDataset(train_samples, val_tf),
        batch_size=128,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    for imgs, labels in loader:
        unnorm = (imgs * std_t + mean_t).clamp(0.0, 1.0) * 255.0
        lum = 0.299 * unnorm[:, 0] + 0.587 * unnorm[:, 1] + 0.114 * unnorm[:, 2]
        b_px = max(1, min(4, lum.shape[1] // 16))
        border_vals = torch.cat(
            [
                lum[:, :b_px, :].reshape(lum.shape[0], -1),
                lum[:, -b_px:, :].reshape(lum.shape[0], -1),
                lum[:, :, :b_px].reshape(lum.shape[0], -1),
                lum[:, :, -b_px:].reshape(lum.shape[0], -1),
            ],
            dim=1,
        )
        is_light_flags = (border_vals.mean(dim=1) >= 128.0).tolist()

        embs = model(imgs.to(device, non_blocking=True)).cpu()
        if occ_sums is not None:
            # Deterministic half-occluded view (bottom 38% masked) so subcenter 2 specializes on partial crops
            occ_imgs = imgs.clone()
            h_img = occ_imgs.shape[2]
            occ_imgs[:, :, int(round(h_img * 0.62)) :, :] = 0.0
            occ_embs = model(occ_imgs.to(device, non_blocking=True)).cpu()
            for o_emb, lbl in zip(occ_embs, labels.tolist()):
                occ_sums[lbl] += o_emb
                occ_counts[lbl] += 1.0
        for emb, lbl, is_light in zip(embs, labels.tolist(), is_light_flags):
            pol = 1 if is_light else 0
            polar_sums[pol, lbl] += emb
            polar_counts[pol, lbl] += 1.0
            all_sums[lbl] += emb
            all_counts[lbl] += 1.0

    out_k = max(2, subcenters)
    final_bank = torch.empty((len(catalog_ids), out_k, dim), dtype=torch.float32)
    for idx in range(len(catalog_ids)):
        has_fallback_clean = float(clean_bank[idx].norm().item()) > 1e-6
        has_any_crops = all_counts[idx].item() > 0
        overall_mean = (
            F.normalize(all_sums[idx] / all_counts[idx], p=2, dim=0)
            if has_any_crops
            else None
        )
        for pol in (0, 1):
            polar_clean = dark_bank[idx] if pol == 0 else light_bank[idx]
            if float(polar_clean.norm().item()) > 1e-6:
                clean_proto = F.normalize(polar_clean, p=2, dim=0)
                has_clean = True
            elif has_fallback_clean:
                clean_proto = clean_bank[idx]
                has_clean = True
            else:
                clean_proto = clean_bank[idx]
                has_clean = False

            if polar_counts[pol, idx].item() > 0:
                crop_proto = F.normalize(
                    polar_sums[pol, idx] / polar_counts[pol, idx], p=2, dim=0
                )
            else:
                crop_proto = overall_mean

            if crop_proto is not None:
                if has_clean:
                    blended = thumb_weight * clean_proto + (1.0 - thumb_weight) * crop_proto
                else:
                    blended = crop_proto
                final_bank[idx, pol] = F.normalize(blended, p=2, dim=0)
            elif has_clean:
                final_bank[idx, pol] = clean_proto
            else:
                final_bank[idx, pol] = torch.zeros(dim, dtype=torch.float32)

        if occ_sums is not None and occ_counts is not None:
            for k in range(2, out_k):
                has_occ = occ_counts[idx].item() > 0
                if has_occ:
                    occ_proto = F.normalize(occ_sums[idx] / occ_counts[idx], p=2, dim=0)
                    if has_fallback_clean:
                        final_bank[idx, k] = F.normalize(0.20 * clean_bank[idx] + 0.80 * occ_proto, p=2, dim=0)
                    else:
                        final_bank[idx, k] = occ_proto
                elif overall_mean is not None:
                    final_bank[idx, k] = overall_mean
                elif has_fallback_clean:
                    final_bank[idx, k] = clean_bank[idx]
                else:
                    final_bank[idx, k] = torch.zeros(dim, dtype=torch.float32)

    return final_bank.numpy().astype(np.float16)


@torch.inference_mode()
def evaluate_loader(
    model: MetricEmbedder,
    prototypes: torch.Tensor,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    protos = F.normalize(prototypes.to(device).float(), p=2, dim=-1)
    if protos.ndim == 3:
        n_cls, n_sub, d = protos.shape
        protos_flat = protos.reshape(n_cls * n_sub, d)
    else:
        n_cls, n_sub = protos.shape[0], 1
        protos_flat = protos

    top1 = 0
    top3 = 0
    mrr_sum = 0.0
    total = 0

    for imgs, labels in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast("cuda", enabled=(device.type == "cuda")):
            embs = model(imgs)
            sims = embs @ protos_flat.t()
            if n_sub > 1:
                sims = sims.view(embs.size(0), n_cls, n_sub).max(dim=-1).values
        top5 = sims.topk(k=min(5, n_cls), dim=-1).indices
        for row_idx in range(labels.size(0)):
            gt = labels[row_idx].item()
            preds = top5[row_idx].tolist()
            if preds[0] == gt:
                top1 += 1
            if gt in preds[:3]:
                top3 += 1
            if gt in preds:
                mrr_sum += 1.0 / (preds.index(gt) + 1)
            total += 1

    return {
        "top1": top1 / max(1, total),
        "top3": top3 / max(1, total),
        "mrr": mrr_sum / max(1, total),
        "count": total,
    }


def train_embedder(
    backbone_name: str = "convnext_nano",
    embedding_dim: int = 256,
    input_size: int = 224,
    epochs: int = 12,
    batch_size: int = 64,
    backbone_lr: float = 1e-4,
    head_lr: float = 1e-3,
    weight_decay: float = 1e-4,
    arcface_margin: float = 0.30,
    arcface_scale: float = 30.0,
    subcenters: int = 2,
    use_gem: bool = False,
    use_occlusion: bool = False,
    artifact_tag: str | None = None,
    warmup_epochs: int = 1,
    patience: int = 4,
    num_workers: int = 4,
    output_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = output_dir or (ASSETS_PATH / "weights")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_name = artifact_tag or backbone_name

    with open(DB_PATH, "r", encoding="utf-8") as f:
        item_db = json.load(f)
    catalog_ids = sorted({int(item["id"]) for item in item_db})

    eval_stems: set[str] = set()
    for eval_sub in ("eval_cal", "eval_test"):
        ev_manifest = DATASET_ROOT / eval_sub / "annotations_val.jsonl"
        if ev_manifest.exists():
            for ln in ev_manifest.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    eval_stems.add(Path(json.loads(ln)["image"]).stem)

    cls_dir = DATASET_ROOT / "classification"
    train_samples, val_samples, _ = stratified_split(
        cls_dir, catalog_ids, val_fraction=0.10, seed=seed, exclude_stems=eval_stems
    )
    if not train_samples or not val_samples:
        raise RuntimeError(f"Insufficient classification crops found in {cls_dir}")

    model = MetricEmbedder(
        backbone_name=backbone_name,
        embedding_dim=embedding_dim,
        input_size=input_size,
        pretrained=True,
        use_gem=use_gem,
    ).to(device)
    arcface = SubCenterArcFaceHead(
        num_classes=len(catalog_ids),
        embedding_dim=embedding_dim,
        num_subcenters=subcenters,
        scale=arcface_scale,
        margin=arcface_margin,
    ).to(device)

    train_tf, val_tf = build_transforms(input_size, model.mean, model.std, use_occlusion=use_occlusion)

    # Initialize sub-center prototypes from clean 420x420 official thumbnails
    dark_init, light_init = compute_clean_thumbnail_prototypes(
        model, catalog_ids, THUMBNAILS_DIR, val_tf, device
    )
    with torch.no_grad():
        arcface.weight[:, 0, :].copy_(dark_init.to(device))
        if subcenters > 1:
            arcface.weight[:, 1, :].copy_(light_init.to(device))
            for k in range(2, subcenters):
                arcface.weight[:, k, :].copy_((0.5 * dark_init + 0.5 * light_init).to(device))

    train_loader = DataLoader(
        CropDataset(train_samples, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        CropDataset(val_samples, val_tf),
        batch_size=128,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": backbone_lr},
            {"params": model.head.parameters(), "lr": head_lr},
            {"params": arcface.parameters(), "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )

    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, warmup_epochs * len(train_loader))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    best_top1 = -1.0
    best_metrics: dict[str, Any] = {}
    best_ckpt_path = out_dir / f"embedder_{save_name}.pt"
    no_improve = 0
    t_start = time.perf_counter()

    print(
        f"Training {backbone_name} (dim={embedding_dim}, size={input_size}) on {device} | "
        f"classes={len(catalog_ids)}, train={len(train_samples)}, val={len(val_samples)}"
    )

    for epoch in range(epochs):
        model.train()
        arcface.train()
        running_loss = 0.0
        steps = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for imgs, labels in loop:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=(device.type == "cuda")):
                embs = model(imgs)
                logits, _ = arcface(embs, labels)
                loss = F.cross_entropy(logits, labels)

            prev_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                scheduler.step()

            running_loss += float(loss.item())
            steps += 1
            loop.set_postfix(loss=f"{running_loss / steps:.4f}")

        with torch.no_grad():
            eval_protos = F.normalize(arcface.weight, p=2, dim=-1)
        metrics = evaluate_loader(model, eval_protos, val_loader, device)
        print(
            f"Epoch {epoch + 1}: val_top1={metrics['top1']*100:.2f}%, "
            f"val_top3={metrics['top3']*100:.2f}%, val_mrr={metrics['mrr']:.4f}"
        )

        if metrics["top1"] > best_top1 + 1e-4:
            best_top1 = metrics["top1"]
            best_metrics = dict(metrics)
            no_improve = 0
            torch.save(
                {
                    "backbone_name": backbone_name,
                    "embedding_dim": embedding_dim,
                    "input_size": input_size,
                    "use_gem": use_gem,
                    "mean": model.mean,
                    "std": model.std,
                    "logit_scale": arcface_scale,
                    "model_state": model.state_dict(),
                    "arcface_state": arcface.state_dict(),
                    "val_metrics": best_metrics,
                },
                best_ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}. Best val_top1={best_top1*100:.2f}%")
                break

    # Reload best weights and build 100%-coverage prototype bank
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])

    proto_bank = build_prototype_bank(
        model=model,
        catalog_ids=catalog_ids,
        thumbnails_dir=THUMBNAILS_DIR,
        train_samples=train_samples,
        val_tf=val_tf,
        device=device,
        num_workers=num_workers,
        subcenters=subcenters,
    )
    blended_metrics = evaluate_loader(
        model, torch.from_numpy(proto_bank.astype(np.float32)), val_loader, device
    )

    proto_path = out_dir / f"prototypes_{save_name}.npz"
    np.savez(
        proto_path,
        embeddings=proto_bank,
        item_ids=np.asarray(catalog_ids, dtype=np.int64),
        logit_scale=np.asarray(arcface_scale, dtype=np.float32),
        temperature=np.asarray(1.0, dtype=np.float32),
        input_size=np.asarray(input_size, dtype=np.int64),
        mean=np.asarray(model.mean, dtype=np.float32),
        std=np.asarray(model.std, dtype=np.float32),
        backbone=np.asarray(backbone_name),
    )

    elapsed = time.perf_counter() - t_start
    summary = {
        "backbone": backbone_name,
        "params": sum(p.numel() for p in model.parameters()),
        "checkpoint": str(best_ckpt_path),
        "prototypes": str(proto_path),
        "arcface_val": best_metrics,
        "blended_val": blended_metrics,
        "train_seconds": round(elapsed, 1),
    }
    print("Training summary:", json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train compact ArcFace visual item embedder.")
    parser.add_argument("--backbone", type=str, default="convnext_nano")
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--subcenters", type=int, default=2)
    parser.add_argument("--gem", action="store_true")
    parser.add_argument("--occlusion", action="store_true")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_embedder(
        backbone_name=args.backbone,
        embedding_dim=args.embedding_dim,
        input_size=args.input_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        subcenters=args.subcenters,
        use_gem=args.gem,
        use_occlusion=args.occlusion,
        artifact_tag=args.tag,
        num_workers=args.num_workers,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
