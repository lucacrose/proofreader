import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import random
import sys
import traceback
from typing import Any

import cv2
import numpy as np
from playwright.sync_api import sync_playwright
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from proofreader.train.settings import (
    AUGMENTER_CONFIG,
    AUGMENTER_PATH,
    BACKGROUNDS_DIR,
    DATASET_ROOT,
    DB_PATH,
    TEMPLATE_FILES,
    THUMBNAILS_DIR,
    setup_dataset_directories,
)

GENERATOR_CONFIG = AUGMENTER_CONFIG["generator"]


def _apply_real_world_degradations(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply Discord-style JPEG/WebP recompression, color shifts, and mild sensor noise."""
    out = img
    if rng.random() < 0.70:
        if rng.random() < GENERATOR_CONFIG.get("webp_recompress_chance", 0.25):
            q = rng.randint(45, 85)
            ok, enc = cv2.imencode(".webp", out, [int(cv2.IMWRITE_WEBP_QUALITY), q])
            if ok:
                out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        elif rng.random() < 0.65:
            q = rng.randint(45, 85)
            ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                out = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        if rng.random() < 0.40:
            out = cv2.convertScaleAbs(
                out, alpha=rng.uniform(0.85, 1.15), beta=rng.randint(-16, 16)
            )

        # Slight per-channel color-profile shift
        if rng.random() < 0.35:
            gains = np.array(
                [rng.uniform(0.94, 1.06), rng.uniform(0.95, 1.05), rng.uniform(0.94, 1.06)],
                dtype=np.float32,
            )
            out = np.clip(out.astype(np.float32) * gains, 0, 255).astype(np.uint8)

        if rng.random() < 0.50:
            noise = np.random.normal(0, rng.uniform(0.4, 2.0), out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def clean_and_save_labels(
    page, width: int, height: int
) -> tuple[list[list[float]], list[dict[str, Any]], list[list[dict[str, Any]]], list[int]]:
    label_data: list[list[float]] = []
    det_records: list[dict[str, Any]] = []
    gt_sides: list[list[dict[str, Any]]] = [[], []]
    visible_robux: list[int] = [0, 0]

    chat_bar = page.query_selector("#chat-main")
    chat_box = chat_bar.bounding_box() if chat_bar and chat_bar.is_visible() else None

    def get_intersection_area(box_a, box_b):
        xa = max(box_a["x"], box_b["x"])
        ya = max(box_a["y"], box_b["y"])
        xb = min(box_a["x"] + box_a["width"], box_b["x"] + box_b["width"])
        yb = min(box_a["y"] + box_a["height"], box_b["y"] + box_b["height"])
        return max(0.0, xb - xa) * max(0.0, yb - ya)

    def get_valid_yolo_data(box, class_id: int, pad: int = 0, visibility_threshold: float = 0.5):
        if not box:
            return None, None

        x1_raw, y1_raw = box["x"] - pad, box["y"] - pad
        x2_raw, y2_raw = box["x"] + box["width"] + pad, box["y"] + box["height"] + pad

        original_area = max(1.0, (x2_raw - x1_raw) * (y2_raw - y1_raw))
        x1, y1 = max(0.0, x1_raw), max(0.0, y1_raw)
        x2, y2 = min(float(width), x2_raw), min(float(height), y2_raw)

        nw, nh = x2 - x1, y2 - y1
        if nw <= 2 or nh <= 2:
            return None, None

        canvas_visible_area = nw * nh
        overlap_with_chat = 0.0
        if chat_box:
            current_box = {"x": x1, "y": y1, "width": nw, "height": nh}
            overlap_with_chat = get_intersection_area(current_box, chat_box)

        actual_visible_area = canvas_visible_area - overlap_with_chat
        if (actual_visible_area / original_area) < visibility_threshold:
            return None, None

        yolo_row = [
            class_id,
            (x1 + nw / 2.0) / width,
            (y1 + nh / 2.0) / height,
            nw / width,
            nh / height,
        ]
        det_record = {
            "class_id": class_id,
            "bbox_xyxy": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
        }
        return yolo_row, det_record

    for item in page.query_selector_all("div[trade-item-card]"):
        if not item.is_visible():
            continue
        card_res, card_det = get_valid_yolo_data(
            item.bounding_box(), 0, pad=4, visibility_threshold=0.4
        )
        if card_res and card_det:
            label_data.append(card_res)
            det_records.append(card_det)

            item_id_str = item.get_attribute("data-item-id") or ""
            side_str = item.get_attribute("data-side-index") or "0"
            if item_id_str:
                side_idx = int(side_str)
                name_el = item.query_selector(".item-card-name")
                gt_name = name_el.get_attribute("title") or name_el.inner_text() if name_el else ""
                gt_sides[side_idx].append(
                    {
                        "id": int(item_id_str),
                        "name": gt_name,
                        "bbox_xyxy": list(card_det["bbox_xyxy"]),
                        "thumb_hidden": item.get_attribute("data-thumb-hidden") == "1",
                        "name_hidden": item.get_attribute("data-name-hidden") == "1",
                    }
                )

            thumb = item.query_selector(".item-card-thumb-container")
            name = item.query_selector(".item-card-name")

            t_box = thumb.bounding_box() if thumb and thumb.is_visible() else None
            n_box = name.bounding_box() if name and name.is_visible() else None

            t_res, t_det = get_valid_yolo_data(t_box, 1, pad=4, visibility_threshold=0.5)
            n_res, n_det = get_valid_yolo_data(n_box, 2, pad=4, visibility_threshold=0.5)
            if t_res:
                label_data.append(t_res)
                det_records.append(t_det)
            if n_res:
                label_data.append(n_res)
                det_records.append(n_det)

    offer_sections = page.query_selector_all(".trade-list-detail-offer")
    for side_idx, offer in enumerate(offer_sections[:2]):
        for section in offer.query_selector_all(".robux-line"):
            if section.is_visible() and "Robux Offered" in section.inner_text():
                res_3, det_3 = get_valid_yolo_data(
                    section.bounding_box(), 3, pad=6, visibility_threshold=0.4
                )
                if res_3:
                    label_data.append(res_3)
                    det_records.append(det_3)
                    val_el = section.query_selector(".robux-line-value")
                    if val_el and val_el.is_visible():
                        res_4, det_4 = get_valid_yolo_data(
                            val_el.bounding_box(), 4, pad=4, visibility_threshold=0.5
                        )
                        if res_4:
                            label_data.append(res_4)
                            det_records.append(det_4)
                            digits = "".join(ch for ch in val_el.inner_text() if ch.isdigit())
                            if digits:
                                visible_robux[side_idx] = int(digits)

    for header in page.query_selector_all("h3.trade-list-detail-offer-header"):
        if not header.is_visible():
            continue
        text = header.inner_text().lower()
        cid = 5 if "gave" in text else 6 if "received" in text else None
        if cid:
            res_h, det_h = get_valid_yolo_data(
                header.bounding_box(), cid, pad=4, visibility_threshold=0.4
            )
            if res_h:
                label_data.append(res_h)
                det_records.append(det_h)

    return label_data, det_records, gt_sides, visible_robux


def _build_guaranteed_plan(
    db: list[dict[str, Any]],
    total_images: int,
    min_per_class: int,
    rng: random.Random,
    train_fraction: float,
    forced_split: str | None = None,
    existing_counts: dict[int, int] | None = None,
    filename_prefix: str = "trade",
) -> list[dict[str, Any]]:
    """Build a deterministic per-image generation plan ensuring >= min_per_class item coverage."""
    valid_items = [
        item for item in db if (THUMBNAILS_DIR / f"{item['id']}.png").exists()
    ]
    if not valid_items:
        raise RuntimeError(f"No thumbnails found in {THUMBNAILS_DIR}")

    pool: list[dict[str, Any]] = []
    if min_per_class > 0:
        if existing_counts is not None:
            for item in valid_items:
                have = existing_counts.get(int(item["id"]), 0)
                if have < min_per_class:
                    needed = int(np.ceil((min_per_class - have) * 1.45)) + 1
                    pool.extend([item] * needed)
            rng.shuffle(pool)
        else:
            for _ in range(min_per_class):
                shuffled = list(valid_items)
                rng.shuffle(shuffled)
                pool.extend(shuffled)

    pool_idx = 0
    plans: list[dict[str, Any]] = []
    task_id = 0
    while pool_idx < len(pool) or task_id < total_images:
        split = forced_split or ("train" if rng.random() < train_fraction else "val")
        is_empty = rng.random() < GENERATOR_CONFIG["empty_trade_chance"]
        one_sided_side = None
        if not is_empty and rng.random() < GENERATOR_CONFIG.get("one_sided_chance", 0.12):
            one_sided_side = rng.choice(["outgoing", "incoming"])

        sides: list[list[dict[str, Any]]] = [[], []]
        if not is_empty:
            for s_idx in (0, 1):
                if (one_sided_side == "outgoing" and s_idx == 1) or (
                    one_sided_side == "incoming" and s_idx == 0
                ):
                    continue
                n_items = rng.randint(1, 4) if one_sided_side else rng.randint(0, 4)
                for _ in range(n_items):
                    if pool_idx < len(pool):
                        chosen = pool[pool_idx]
                        pool_idx += 1
                    else:
                        chosen = rng.choice(valid_items)
                    sides[s_idx].append(chosen)

        plans.append(
            {
                "task_id": task_id,
                "output_name": f"{filename_prefix}_{task_id:05d}",
                "split": split,
                "is_empty": is_empty,
                "one_sided_side": one_sided_side,
                "sides": sides,
                "seed": rng.randint(0, 2**31 - 1),
            }
        )
        task_id += 1
    return plans


def generate_single_image(
    page,
    plan: dict[str, Any],
    backgrounds_count: int,
    augmenter_js: str,
    dataset_root: Path,
    save_classification_crops: bool = True,
) -> dict[str, Any]:
    rng = random.Random(plan["seed"])
    split = plan["split"]
    task_id = plan["task_id"]
    output_name = plan.get("output_name", f"trade_{task_id:05d}")

    img_dir = dataset_root / split / "images"
    lbl_dir = dataset_root / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    trade_input = [
        [
            {
                "id": int(item["id"]),
                "name": item["name"],
                "path": f"../../../../assets/thumbnails/{item['id']}.png",
            }
            for item in side_items
        ]
        for side_items in plan["sides"]
    ]

    is_mobile = rng.random() < GENERATOR_CONFIG.get("mobile_viewport_chance", 0.15)
    if is_mobile:
        width = rng.randint(360, 560)
        aspect_ratio = rng.uniform(0.45, 0.80)
        height = max(640, min(1400, int(width / aspect_ratio)))
    else:
        aspect_ratio = rng.uniform(
            GENERATOR_CONFIG["aspect_ratio_min"], GENERATOR_CONFIG["aspect_ratio_max"]
        )
        width = rng.randint(GENERATOR_CONFIG["width_min"], GENERATOR_CONFIG["width_max"])
        height = int(width / aspect_ratio)
        height = max(GENERATOR_CONFIG["height_min"], min(height, GENERATOR_CONFIG["height_max"]))

    page.set_viewport_size({"width": width, "height": height})
    random_file = rng.choice(TEMPLATE_FILES)
    page.goto(Path(random_file).resolve().as_uri())

    zoom_factor = rng.uniform(0.75, 1.35) if is_mobile else rng.uniform(0.5, 2.0)
    page.evaluate(f"document.body.style.zoom = '{zoom_factor}'")
    eval_options = {
        "one_sided_side": plan["one_sided_side"],
        "expand_chat": rng.random() < GENERATOR_CONFIG.get("chat_overlap_chance", 0.25),
    }
    page.evaluate(
        augmenter_js,
        [trade_input, plan["is_empty"], backgrounds_count, AUGMENTER_CONFIG, eval_options],
    )

    page.evaluate(
        """
        async () => {
            const imgs = Array.from(document.querySelectorAll('img'));
            await Promise.all(imgs.map(img => {
                if (img.complete) return Promise.resolve();
                return new Promise((resolve) => {
                    img.onload = resolve;
                    img.onerror = resolve;
                });
            }));
            await new Promise(r => requestAnimationFrame(r));
        }
        """
    )

    label_data, det_records, gt_sides, visible_robux = clean_and_save_labels(page, width, height)

    img_buffer = page.screenshot(type="jpeg", quality=100)
    nparr = np.frombuffer(img_buffer, np.uint8)
    full_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if save_classification_crops:
        item_cards = page.query_selector_all("div[trade-item-card]")
        for i, card in enumerate(item_cards):
            if not (card.is_visible() and float(card.evaluate("el => getComputedStyle(el).opacity")) > 0):
                continue
            item_id_str = card.get_attribute("data-item-id") or ""
            if not item_id_str:
                continue
            item_id = int(item_id_str)
            thumb_container = card.query_selector(".item-card-thumb-container")
            if thumb_container and thumb_container.is_visible():
                box = thumb_container.bounding_box()
                if box:
                    pad = 4
                    off_x = rng.randint(-3, 3)
                    off_y = rng.randint(-3, 3)
                    x1 = int(box["x"] - pad + off_x)
                    y1 = int(box["y"] - pad + off_y)
                    x2 = int(box["x"] + box["width"] + pad + off_x)
                    y2 = int(box["y"] + box["height"] + pad + off_y)
                    if 0 <= x1 and 0 <= y1 and x2 <= width and y2 <= height and x2 > x1 and y2 > y1:
                        crop = full_img[y1:y2, x1:x2]
                        if crop.size > 0:
                            class_dir = dataset_root / "classification" / str(item_id)
                            class_dir.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(
                                str(class_dir / f"{output_name}_{i}.jpg"),
                                crop,
                                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                            )

    degraded_img = _apply_real_world_degradations(full_img, rng)
    img_path = img_dir / f"{output_name}.jpg"
    lbl_path = lbl_dir / f"{output_name}.txt"
    cv2.imwrite(str(img_path), degraded_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    with open(lbl_path, "w", encoding="utf-8") as f:
        for label in label_data:
            f.write(
                f"{label[0]} {label[1]:.6f} {label[2]:.6f} {label[3]:.6f} {label[4]:.6f}\n"
            )

    try:
        img_rel = str(img_path.relative_to(dataset_root))
        lbl_rel = str(lbl_path.relative_to(dataset_root))
    except ValueError:
        img_rel = str(img_path)
        lbl_rel = str(lbl_path)
    return {
        "image": img_rel,
        "yolo_label": lbl_rel,
        "split": split,
        "is_mobile": is_mobile,
        "one_sided": plan["one_sided_side"],
        "detections": det_records,
        "outgoing": {"robux_value": int(visible_robux[0]), "items": gt_sides[0]},
        "incoming": {"robux_value": int(visible_robux[1]), "items": gt_sides[1]},
    }


def process_batch(
    plans: list[dict[str, Any]],
    backgrounds_count: int,
    dataset_root_str: str,
    save_classification_crops: bool,
    progress_counter,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    dataset_root = Path(dataset_root_str)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=["--disable-gpu", "--disable-dev-shm-usage", "--no-sandbox"],
            )
            context = browser.new_context()
            page = context.new_page()

            with open(AUGMENTER_PATH, "r", encoding="utf-8") as f:
                augmenter_js = f.read()

            for plan in plans:
                rec = generate_single_image(
                    page=page,
                    plan=plan,
                    backgrounds_count=backgrounds_count,
                    augmenter_js=augmenter_js,
                    dataset_root=dataset_root,
                    save_classification_crops=save_classification_crops,
                )
                records.append(rec)
                if progress_counter is not None:
                    progress_counter.value += 1

            browser.close()
    except Exception:
        print(f"Batch failed starting at {plans[0]['task_id'] if plans else 'empty'}:")
        traceback.print_exc()
    return records


def run_mass_generation(
    total_images: int = 16384,
    max_workers: int = 16,
    min_per_class: int = 15,
    dataset_root: Path | None = None,
    force_reset: bool = True,
    save_classification_crops: bool = True,
    forced_split: str | None = None,
    top_up_classification: bool = False,
    seed: int = 42,
) -> Path:
    with open(DB_PATH, "r", encoding="utf-8") as f:
        db = json.load(f)

    target_root = dataset_root or DATASET_ROOT
    if top_up_classification:
        force_reset = False

    if dataset_root is None:
        setup_dataset_directories(force_reset=force_reset)
    else:
        if force_reset and target_root.exists():
            import shutil
            shutil.rmtree(target_root)
        target_root.mkdir(parents=True, exist_ok=True)

    existing_counts = None
    prefix = "trade"
    if top_up_classification:
        cls_dir = target_root / "classification"
        existing_counts = {}
        if cls_dir.exists():
            for d in cls_dir.iterdir():
                if d.is_dir() and d.name.isdigit():
                    existing_counts[int(d.name)] = len(list(d.glob("*.*")))
        prefix = "topup"

    rng = random.Random(seed)
    plans = _build_guaranteed_plan(
        db=db,
        total_images=total_images,
        min_per_class=min_per_class,
        rng=rng,
        train_fraction=GENERATOR_CONFIG["train_split_fraction"],
        forced_split=forced_split,
        existing_counts=existing_counts,
        filename_prefix=prefix,
    )

    actual_total = len(plans)
    batch_size = max(1, min(250, actual_total // max(1, max_workers)))
    chunks = [plans[i : i + batch_size] for i in range(0, actual_total, batch_size)]

    backgrounds_count = (
        len([f for f in BACKGROUNDS_DIR.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if BACKGROUNDS_DIR.exists()
        else 0
    )

    print(
        f"Generating {actual_total} images (min_per_class={min_per_class}) "
        f"using {min(max_workers, len(chunks))} workers into {target_root}..."
    )

    all_records: list[dict[str, Any]] = []
    if max_workers <= 1 or len(chunks) == 1:
        with tqdm(total=actual_total, desc="Generating Images") as pbar:
            for chunk in chunks:
                recs = process_batch(
                    chunk, backgrounds_count, str(target_root), save_classification_crops, None
                )
                all_records.extend(recs)
                pbar.update(len(chunk))
    else:
        manager = multiprocessing.Manager()
        progress_counter = manager.Value("i", 0)
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    process_batch,
                    chunk,
                    backgrounds_count,
                    str(target_root),
                    save_classification_crops,
                    progress_counter,
                )
                for chunk in chunks
            ]
            with tqdm(total=actual_total, desc="Generating Images") as pbar:
                last_val = 0
                while True:
                    _, not_done = concurrent.futures.wait(futures, timeout=0.5)
                    current_val = progress_counter.value
                    pbar.update(current_val - last_val)
                    last_val = current_val
                    if not not_done:
                        break
            for fut in futures:
                all_records.extend(fut.result())

    # Write per-split JSONL manifests for evaluation and calibration
    by_split: dict[str, list[dict[str, Any]]] = {}
    for rec in all_records:
        by_split.setdefault(rec["split"], []).append(rec)
    for split_name, split_recs in by_split.items():
        manifest_path = target_root / f"annotations_{split_name}.jsonl"
        with open(manifest_path, "w", encoding="utf-8") as f:
            for rec in split_recs:
                f.write(json.dumps(rec) + "\n")

    return target_root


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Roblox trade screenshots & ground-truth manifests.")
    parser.add_argument("--total-images", type=int, default=GENERATOR_CONFIG["total_images"])
    parser.add_argument("--min-per-class", type=int, default=GENERATOR_CONFIG.get("min_per_class", 15))
    parser.add_argument("--workers", type=int, default=GENERATOR_CONFIG["max_workers"])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", type=str, default=None, choices=["train", "val"])
    parser.add_argument("--no-reset", action="store_true")
    parser.add_argument("--no-crops", action="store_true")
    parser.add_argument("--top-up-classification", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_mass_generation(
        total_images=args.total_images,
        max_workers=args.workers,
        min_per_class=args.min_per_class,
        dataset_root=args.output_dir,
        force_reset=not args.no_reset,
        save_classification_crops=not args.no_crops,
        forced_split=args.split,
        top_up_classification=args.top_up_classification,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
