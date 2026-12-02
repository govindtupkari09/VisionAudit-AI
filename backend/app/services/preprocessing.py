import os
import json
import cv2

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")
)

IMAGE_DIR = os.path.join(BASE_DIR, "dataset", "images")
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset", "processed")

ANNOTATION_FILE = os.path.join(
    BASE_DIR, "dataset", "annotations", "instances_pcb.json"
)

OUTPUT_JSON = os.path.join(
    BASE_DIR, "dataset", "annotations",
    "instances_pcb_processed.json"
)

TARGET_SIZE = 640


def resize_image(image):
    height, width = image.shape[:2]

    scale = min(TARGET_SIZE / width, TARGET_SIZE / height)

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    canvas = cv2.copyMakeBorder(
        resized,
        0,
        TARGET_SIZE - new_height,
        0,
        TARGET_SIZE - new_width,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )

    return canvas, scale


def transform_bbox(bbox, scale, flip=False):
    x, y, width, height = bbox

    x *= scale
    y *= scale
    width *= scale
    height *= scale

    if flip:
        x = TARGET_SIZE - (x + width)

    return [
        round(x, 2),
        round(y, 2),
        round(width, 2),
        round(height, 2)
    ]


def preprocess_dataset():

    with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
        coco = json.load(file)

    processed_coco = {
        "info": coco["info"],
        "licenses": coco["licenses"],
        "categories": coco["categories"],
        "images": [],
        "annotations": []
    }

    annotations_by_image = {}

    for ann in coco["annotations"]:
        annotations_by_image.setdefault(
            ann["image_id"], []
        ).append(ann)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_id = 1
    annotation_id = 1

    for image_info in coco["images"]:

        image_path = os.path.join(
            IMAGE_DIR,
            image_info["file_name"]
        )

        image = cv2.imread(image_path)

        if image is None:
            print("Skipped:", image_path)
            continue

        resized, scale = resize_image(image)

        category_name = os.path.dirname(image_info["file_name"])
        filename = os.path.basename(image_info["file_name"])

        output_folder = os.path.join(OUTPUT_DIR, category_name)
        os.makedirs(output_folder, exist_ok=True)

        variants = [
            ("resized", resized, False),
            ("flipped", cv2.flip(resized, 1), True)
        ]

        for prefix, variant, is_flipped in variants:

            output_filename = f"{prefix}_{filename}"
            output_path = os.path.join(
                output_folder, output_filename
            )

            cv2.imwrite(output_path, variant)

            processed_coco["images"].append({
                "id": image_id,
                "file_name": f"{category_name}/{output_filename}",
                "width": TARGET_SIZE,
                "height": TARGET_SIZE
            })

            for ann in annotations_by_image.get(image_info["id"], []):

                bbox = transform_bbox(
                    ann["bbox"], scale, is_flipped
                )

                x, y, w, h = bbox

                if w <= 0 or h <= 0:
                    continue

                processed_coco["annotations"].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": ann["category_id"],
                    "bbox": bbox,
                    "area": round(w * h, 2),
                    "iscrowd": ann.get("iscrowd", 0),
                    "score": ann.get("score", 0)
                })

                annotation_id += 1

            image_id += 1

        print("Processed:", image_info["file_name"])

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(processed_coco, file, indent=4)

    print("\n========== PREPROCESSING COMPLETED ==========")
    print("Original images:", len(coco["images"]))
    print("Processed images:", len(processed_coco["images"]))
    print("Processed annotations:", len(processed_coco["annotations"]))
    print("Output:", OUTPUT_DIR)
    print("COCO JSON:", OUTPUT_JSON)


if __name__ == "__main__":
    preprocess_dataset()
