import json

JSON_PATH = "dataset/annotations/instances_pcb.json"

with open(JSON_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

images = data["images"]
annotations = data["annotations"]
categories = data["categories"]

image_ids = {image["id"] for image in images}
category_ids = {category["id"] for category in categories}

errors = []

for ann in annotations:
    if ann["image_id"] not in image_ids:
        errors.append(f"Invalid image_id: {ann['id']}")

    if ann["category_id"] not in category_ids:
        errors.append(f"Invalid category_id: {ann['id']}")

    if len(ann["bbox"]) != 4:
        errors.append(f"Invalid bbox: {ann['id']}")
        continue

    x, y, width, height = ann["bbox"]

    if width <= 0 or height <= 0:
        errors.append(f"Invalid bbox dimensions: {ann['id']}")

print("========== COCO VALIDATION ==========")
print("Images:", len(images))
print("Annotations:", len(annotations))
print("Categories:", len(categories))
print("Validation errors:", len(errors))

if errors:
    for error in errors[:10]:
        print(error)
else:
    print("COCO JSON validation passed!")
