import json
import os
from pathlib import Path
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from tqdm import tqdm

from proofreader.train.settings import DB_PATH, THUMBNAILS_DIR, TRAIN_THUMBNAILS_DIR


def _request_with_retry(
    method: str,
    url: str,
    *,
    max_retries: int = 5,
    base_delay: float = 1.0,
    **kwargs,
) -> requests.Response:
    """Perform an HTTP request with exponential backoff on rate limits and transient errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.request(method, url, **kwargs)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                retry_after = resp.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.replace(".", "", 1).isdigit()
                    else base_delay * (2 ** attempt) + random.uniform(0.0, 0.5)
                )
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt + 1 >= max_retries:
                break
            time.sleep(base_delay * (2 ** attempt) + random.uniform(0.0, 0.5))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Request failed after {max_retries} attempts: {url}")


def fetch_all_ids() -> dict[int, dict[str, str]]:
    unique_items: dict[int, dict[str, str]] = {}

    print("Fetching from Rolimons...")
    try:
        r_roli = _request_with_retry(
            "GET", "https://www.rolimons.com/itemapi/itemdetails", timeout=30
        )
        roli_data = r_roli.json()["items"]
        for item_id, details in roli_data.items():
            unique_items[int(item_id)] = {
                "name": details[0],
                "type": "Asset",
            }
    except Exception as exc:
        print(f"Rolimons fetch failed: {exc}")

    print("Fetching from Roblox Catalog...")
    cursor = ""
    while True:
        url = (
            "https://catalog.roblox.com/v2/search/items/details"
            "?taxonomy=tZsUsd2BqGViQrJ9Vs3Wah&creatorName=Roblox&salesTypeFilter=2"
            f"&includeNotForSale=true&limit=120&cursor={cursor}"
        )
        try:
            resp = _request_with_retry("GET", url, timeout=30)
        except Exception as exc:
            print(f"Roblox catalog fetch stopped: {exc}")
            break

        data = resp.json()
        for item in data.get("data", []):
            item_id = int(item["id"])
            if item_id not in unique_items:
                item_type = item.get("itemType")
                unique_items[item_id] = {
                    "name": item["name"],
                    "type": "BundleThumbnail" if item_type == "Bundle" else "Asset",
                }

        cursor = data.get("nextPageCursor")
        if not cursor:
            break
        print(f"Advanced to cursor: {cursor[:10]}...")

    return unique_items


def _download_single_image(thumb: dict, pbar: tqdm) -> None:
    target_id = thumb["targetId"]
    img_url = thumb.get("imageUrl")
    img_path = THUMBNAILS_DIR / f"{target_id}.png"

    if not img_path.exists() and thumb.get("state") == "Completed" and img_url:
        try:
            response = _request_with_retry("GET", img_url, timeout=15)
            tmp_path = img_path.with_suffix(".png.tmp")
            with open(tmp_path, "wb") as f:
                f.write(response.content)
            tmp_path.replace(img_path)
        except Exception as exc:
            print(f"Failed to download {target_id}: {exc}")

    pbar.update(1)


def download_thumbnails(items: list[dict]) -> None:
    THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
    to_download = [
        item for item in items if not (THUMBNAILS_DIR / f"{item['id']}.png").exists()
    ]

    if not to_download:
        print("All thumbnails already exist.")
        return

    all_thumbs = []
    print(f"Fetching metadata for {len(to_download)} items...")

    for i in tqdm(range(0, len(to_download), 100), desc="Metadata"):
        batch = to_download[i : i + 100]
        requests_data = [
            {
                "requestId": (
                    f"{item['id']}::{item['type']}:420x420:webp:regular:::false:false"
                ),
                "type": item["type"],
                "targetId": item["id"],
                "token": "",
                "format": "webp",
                "size": "420x420",
                "version": "",
            }
            for item in batch
        ]

        try:
            resp = _request_with_retry(
                "POST",
                "https://thumbnails.roblox.com/v1/batch",
                json=requests_data,
                headers={"Accept": "application/json"},
                timeout=30,
            )
            all_thumbs.extend(resp.json().get("data", []))
        except Exception as exc:
            print(f"Batch request failed: {exc}")

    print(f"Downloading {len(all_thumbs)} images...")
    with tqdm(total=len(all_thumbs), desc="Downloading") as pbar:
        with ThreadPoolExecutor(max_workers=15) as executor:
            list(executor.map(lambda thumb: _download_single_image(thumb, pbar), all_thumbs))

    print("Finished downloading thumbnails.")


def append_database(unique_items: dict[int, dict[str, str]]) -> list[dict]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        with open(DB_PATH, "r", encoding="utf-8") as f:
            existing = json.load(f)
    else:
        existing = []

    existing_ids = {int(item["id"]) for item in existing}
    appended = 0

    for item_id, details in unique_items.items():
        iid = int(item_id)
        if iid not in existing_ids:
            existing.append(
                {
                    "id": iid,
                    "name": details["name"],
                    "type": details["type"],
                }
            )
            existing_ids.add(iid)
            appended += 1

    tmp_path = Path(str(DB_PATH) + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, separators=(",", ":"))
    tmp_path.replace(DB_PATH)

    print(f"Appended: {appended} | Total: {len(existing)}")
    return existing


def organize_files(id_to_name: dict[str, str]) -> None:
    TRAIN_THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
    THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)

    for filename in os.listdir(THUMBNAILS_DIR):
        if filename.endswith(".png"):
            item_id = filename.split(".")[0]
            if item_id in id_to_name:
                class_folder = TRAIN_THUMBNAILS_DIR / item_id
                class_folder.mkdir(parents=True, exist_ok=True)
                shutil.copy2(THUMBNAILS_DIR / filename, class_folder / filename)

    print(f"Organized images into {len(os.listdir(TRAIN_THUMBNAILS_DIR))} classes.")


if __name__ == "__main__":
    all_items = fetch_all_ids()
    database = append_database(all_items)
    download_thumbnails(database)
    organize_files({str(item["id"]): item["name"] for item in database})
    print("Setup Complete! Your repo is now populated with data assets.")
