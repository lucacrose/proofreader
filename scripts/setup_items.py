import requests
import json
import os
import shutil
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from proofreader.core.config import THUMBNAILS_DIR, TRAIN_THUMBNAILS_DIR, DB_PATH, DEVICE

THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)

def fetch_all_ids():
    unique_items = {}

    print("Fetching from Rolimons...")
    try:
        r_roli = requests.get("https://www.rolimons.com/itemapi/itemdetails")
        roli_data = r_roli.json()["items"]
        for item_id, details in roli_data.items():
            unique_items[int(item_id)] = {
                "name": details[0],
                "type": "Asset"
            }
    except Exception as e:
        print(f"Rolimons fetch failed: {e}")
    
    print("Fetching from Roblox Catalog...")
    cursor = ""
    while True:
        url = f"https://catalog.roblox.com/v2/search/items/details?taxonomy=tZsUsd2BqGViQrJ9Vs3Wah&creatorName=Roblox&salesTypeFilter=2&includeNotForSale=true&limit=120&cursor={cursor}"
        resp = requests.get(url)
        if resp.status_code != 200: break
        
        data = resp.json()
        for item in data.get("data", []):
            item_id = int(item["id"])
            if item_id not in unique_items:
                item_type = item.get("itemType")

                unique_items[item_id] = {
                    "name": item["name"],
                    "type": "BundleThumbnail" if item_type == "Bundle" else "Asset"
                }

        cursor = data.get("nextPageCursor")
        if not cursor: break
        print(f"Advanced to cursor: {cursor[:10]}...")

    return unique_items

def _download_single_image(thumb, pbar):
    target_id = thumb["targetId"]
    img_url = thumb.get("imageUrl")
    img_path = THUMBNAILS_DIR / f"{target_id}.png"

    if not img_path.exists() and thumb.get("state") == "Completed" and img_url:
        try:
            response = requests.get(img_url, timeout=15)
            response.raise_for_status()

            with open(img_path, "wb") as f:
                f.write(response.content)

        except Exception as e:
            print(f"Failed to download {target_id}: {e}")

    pbar.update(1)

def download_thumbnails(items):
    to_download = [
        item for item in items
        if not (THUMBNAILS_DIR / f"{item['id']}.png").exists()
    ]

    if not to_download:
        print("✅ All thumbnails already exist.")
        return

    all_thumbs = []
    print(f"📡 Fetching metadata for {len(to_download)} items...")

    for i in tqdm(range(0, len(to_download), 100), desc="Metadata"):
        batch = to_download[i:i + 100]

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
                "version": ""
            }
            for item in batch
        ]

        try:
            resp = requests.post(
                "https://thumbnails.roblox.com/v1/batch",
                json=requests_data,
                headers={"Accept": "application/json"},
                timeout=30
            )
            resp.raise_for_status()
            all_thumbs.extend(resp.json().get("data", []))

        except Exception as e:
            print(f"Batch request failed: {e}")

    print(f"💾 Downloading {len(all_thumbs)} images...")

    with tqdm(total=len(all_thumbs), desc="Downloading") as pbar:
        with ThreadPoolExecutor(max_workers=15) as executor:
            list(
                executor.map(
                    lambda thumb: _download_single_image(thumb, pbar),
                    all_thumbs
                )
            )

    print("✨ Finished!")

def append_database(unique_items):
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "r") as f:
            existing = json.load(f)
    else:
        existing = []

    existing_ids = {item["id"] for item in existing}
    appended = 0

    for k, v in unique_items.items():
        item_id = int(k)
        if item_id not in existing_ids:
            existing.append({
                "id": item_id,
                "name": v["name"],
                "type": v["type"]
            })
            existing_ids.add(item_id)
            appended += 1

    with open(DB_PATH, "w") as f:
        json.dump(existing, f, separators=(',', ':'))

    print(f"Appended: {appended} | Total: {len(existing)}")

    return existing

def organize_files(id_to_name):
    os.makedirs(TRAIN_THUMBNAILS_DIR, exist_ok=True)

    for filename in os.listdir(THUMBNAILS_DIR):
        if filename.endswith(".png"):
            item_id = filename.split(".")[0]
            if item_id in id_to_name:
                class_folder = os.path.join(TRAIN_THUMBNAILS_DIR, item_id)
                os.makedirs(class_folder, exist_ok=True)
                shutil.copy(os.path.join(THUMBNAILS_DIR, filename), class_folder)

    print(f"Organized images into {len(os.listdir(TRAIN_THUMBNAILS_DIR))} classes.")

if __name__ == "__main__":
    all_items = fetch_all_ids()

    database = append_database(all_items)

    download_thumbnails(database)

    organize_files({str(item["id"]): item["name"] for item in database})
    
    print("Setup Complete! Your repo is now populated with data assets.")
