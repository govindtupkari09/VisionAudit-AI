import os
import time
import json
import hashlib
import requests

from io import BytesIO
from PIL import Image
from playwright.sync_api import sync_playwright


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "../../dataset/images"
    )
)

CATEGORIES = {
    "resistors": "PCB electronic resistor component",
    "capacitors": "PCB electronic capacitor component",
    "ics": "PCB integrated circuit IC chip",
    "connectors": "PCB electronic board connectors"
}

TARGETS = {
    "resistors": 40,
    "capacitors": 40,
    "ics": 35,
    "connectors": 35
}

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}


# ==========================================
# IMAGE COLLECTION FUNCTION
# ==========================================

def collect_images(category, search_query, limit=40):

    save_dir = os.path.join(BASE_DIR, category)
    os.makedirs(save_dir, exist_ok=True)

    downloaded = len([
    file for file in os.listdir(save_dir)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
])
    seen_hashes = set()
    image_urls = []

    print(f"\nSearching images for: {category}")

    # STEP 1: Scrape image URLs using Playwright

    try:

        with sync_playwright() as p:

            browser = p.chromium.launch(headless=True)

            page = browser.new_page(
                viewport={
                    "width": 1400,
                    "height": 900
                }
            )

            search_url = (
                "https://www.bing.com/images/search?q="
                + requests.utils.quote(search_query)
            )

            page.goto(
                search_url,
                wait_until="domcontentloaded",
                timeout=60000
            )

            time.sleep(4)

            # Scroll page to load more images

            for _ in range(6):
                page.mouse.wheel(0, 2000)
                time.sleep(1)

            # Extract original image URLs

            image_data = page.locator("a.iusc").evaluate_all("""
                elements => elements.map(element => {
                    try {
                        const data = JSON.parse(
                            element.getAttribute('m')
                        );

                        return data.murl || null;

                    } catch (error) {
                        return null;
                    }
                }).filter(url => url && url.startsWith('http'))
            """)

            image_urls = list(dict.fromkeys(image_data))

            print(
                f"Found {len(image_urls)} image URLs"
            )

            browser.close()

    except Exception as error:

        print(
            f"Scraping error: {type(error).__name__}: {error}"
        )

        return {
            "category": category,
            "downloaded": 0,
            "target": limit
        }

    # STEP 2: Download images

    for url in image_urls:

        if downloaded >= limit:
            break

        try:

            response = requests.get(
                url,
                headers=HEADERS,
                timeout=20
            )

            response.raise_for_status()

            image = Image.open(
                BytesIO(response.content)
            ).convert("RGB")

            width, height = image.size

            # Ignore small images

            if width < 256 or height < 256:
                continue

            # Check duplicate images

            image_hash = hashlib.md5(
                image.tobytes()
            ).hexdigest()

            if image_hash in seen_hashes:
                continue

            seen_hashes.add(image_hash)

            # Save image

            filename = (
                f"{category}_{downloaded + 1:04d}.jpg"
            )

            image_path = os.path.join(
                save_dir,
                filename
            )

            image.save(
                image_path,
                format="JPEG",
                quality=95
            )

            downloaded += 1

            print(
                f"[{category}] Downloaded: {filename}"
            )

        except Exception as error:

            print(
                f"Download failed: {type(error).__name__}: {error}"
            )

    # STEP 3: Return result

    print(
        f"\n{category}: {downloaded}/{limit} images collected"
    )

    return {
        "category": category,
        "downloaded": downloaded,
        "target": limit
    }


# ==========================================
# COMPLETE PCB DATASET COLLECTION
# ==========================================

def collect_pcb_dataset():

    results = []

    print("\n====================================")
    print("VISIONAUDIT AI - DATA COLLECTION")
    print("====================================")

    for category, query in CATEGORIES.items():

        print(f"\nCollecting: {category}")

        result = collect_images(
            category=category,
            search_query=query,
            limit=TARGETS[category]
        )

        results.append(result)

    total_downloaded = sum(
        item["downloaded"]
        for item in results
    )

    print("\n========== FINAL SUMMARY ==========")

    for item in results:

        print(
            f"{item['category']}: "
            f"{item['downloaded']}/{item['target']}"
        )

    print("-----------------------------------")

    print(
        f"Total downloaded: {total_downloaded}/150"
    )

    return {
        "results": results,
        "total_downloaded": total_downloaded,
        "target": 150
    }