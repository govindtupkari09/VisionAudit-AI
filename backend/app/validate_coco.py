import json
import os

JSON_PATH = "dataset/annotations/instances_pcb.json"

with open(JSON_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

images = data["images"]
annotations = data["annotations"]
categories = data["categories"]

image_ids = {image["id"] for image in images}
category_ids = {category["id"] for category in categories}

errors = []

for annotation in annotations:

    if annotation["image_id"] not in image_ids:
        errors.append(f"Invalid image_id: {annotation['id']}")

    if annotation["category_id"] not in category_ids:
        errors.append(f"Invalid category_id: {annotation['id']}")

    if len(annotation["bbox"]) != 4:
        errors.append(f"Invalid bbox: {annotation['id']}")

    x, y, width, height = annotation["bbox"]

    if width <= 0 or height <= 0:
        errors.append(f"Invalid bbox dimensions: {annotation['id']}")

print("========== COCO VALIDATION ==========")
print("Images:", len(images))
print("Annotations:", len(annotations))
print("Categories:", len(categories))
print("Validation errors:", len(errors))

if errors:
    print("\nErrors:")
    for error in errors[:10]:
        print(error)
else:
    print("\nCOCO JSON validation passed!")