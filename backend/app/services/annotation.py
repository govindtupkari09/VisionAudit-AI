import os
import json
import torch

from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection
)

MODEL_ID = "IDEA-Research/grounding-dino-tiny"

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")
)

IMAGE_DIR = os.path.join(BASE_DIR, "dataset", "images")
ANNOTATION_DIR = os.path.join(BASE_DIR, "dataset", "annotations")

OUTPUT_JSON = os.path.join(
    ANNOTATION_DIR,
    "instances_pcb.json"
)

DEVICE = "cpu"

CATEGORIES = [
    {"id": 1, "name": "resistors", "prompt": "resistor"},
    {"id": 2, "name": "capacitors", "prompt": "capacitor"},
    {"id": 3, "name": "ics", "prompt": "integrated circuit"},
    {"id": 4, "name": "connectors", "prompt": "connector"}
]


def annotate_dataset():

    print("Loading Grounding DINO model...")

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_ID
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully!")

    os.makedirs(ANNOTATION_DIR, exist_ok=True)

    coco = {
        "info": {
            "description": "VisionAudit AI PCB Dataset",
            "version": "1.0"
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": CATEGORIES
    }

    image_id = 1
    annotation_id = 1
    total_detections = 0

    for category in CATEGORIES:

        category_name = category["name"]
        prompt = category["prompt"]

        category_path = os.path.join(
            IMAGE_DIR,
            category_name
        )

        if not os.path.exists(category_path):
            print(f"Missing folder: {category_name}")
            continue

        files = [
            f for f in os.listdir(category_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"\nProcessing {category_name}: {len(files)} images")

        for filename in files:

            image_path = os.path.join(
                category_path,
                filename
            )

            try:
                image = Image.open(image_path).convert("RGB")

                width, height = image.size

                coco["images"].append({
                    "id": image_id,
                    "file_name": f"{category_name}/{filename}",
                    "width": width,
                    "height": height
                })

                inputs = processor(
                    images=image,
                    text=[[prompt]],
                    return_tensors="pt"
                ).to(DEVICE)

                with torch.no_grad():
                    outputs = model(**inputs)

                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=0.25,
                    text_threshold=0.20,
                    target_sizes=[(height, width)]
                )

                result = results[0]

                boxes = result["boxes"]
                scores = result["scores"]

                for box, score in zip(boxes, scores):

                    x1, y1, x2, y2 = box.tolist()

                    x1 = max(0, min(x1, width))
                    y1 = max(0, min(y1, height))
                    x2 = max(0, min(x2, width))
                    y2 = max(0, min(y2, height))

                    box_width = x2 - x1
                    box_height = y2 - y1

                    if box_width <= 0 or box_height <= 0:
                        continue

                    coco["annotations"].append({
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": category["id"],
                        "bbox": [
                            round(x1, 2),
                            round(y1, 2),
                            round(box_width, 2),
                            round(box_height, 2)
                        ],
                        "area": round(box_width * box_height, 2),
                        "iscrowd": 0,
                        "score": round(score.item(), 4)
                    })

                    annotation_id += 1
                    total_detections += 1

                print(
                    f"Processed: {filename} | "
                    f"Detections: {len(boxes)}"
                )

                image_id += 1

            except Exception as error:
                print(f"Error processing {filename}: {error}")

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(coco, file, indent=4)

    print("\n========== ANNOTATION COMPLETED ==========")
    print("Images processed:", len(coco["images"]))
    print("Total detections:", total_detections)
    print("COCO JSON saved:", OUTPUT_JSON)

    return {
        "images": len(coco["images"]),
        "annotations": total_detections,
        "output": OUTPUT_JSON
    }