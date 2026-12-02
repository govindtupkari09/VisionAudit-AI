import torch
from PIL import Image, ImageDraw
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection
)

# Configuration
MODEL_ID = "IDEA-Research/grounding-dino-tiny"

IMAGE_PATH = "dataset/images/resistors/resistors_0001.jpg"

OUTPUT_PATH = "dataset/grounding_dino_test.jpg"

DEVICE = "cpu"


def main():

    print("Loading Grounding DINO model...")

    # Load processor and model
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_ID
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully!")

    # Load PCB image
    image = Image.open(IMAGE_PATH).convert("RGB")

    print("Image size:", image.size)

    # PCB component labels
    text_labels = [[
        "resistor",
        "capacitor",
        "integrated circuit",
        "connector"
    ]]

    # Prepare input
    inputs = processor(
        images=image,
        text=text_labels,
        return_tensors="pt"
    ).to(DEVICE)

    print("Running object detection...")

    # Model inference
    with torch.no_grad():

        outputs = model(**inputs)

    # Process predictions
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=0.25,
        text_threshold=0.20,
        target_sizes=[(image.height, image.width)]
    )

    result = results[0]

    boxes = result["boxes"]
    scores = result["scores"]
    labels = result["text_labels"]

    # Draw bounding boxes
    draw = ImageDraw.Draw(image)

    detection_count = 0

    for box, score, label in zip(boxes, scores, labels):

        x1, y1, x2, y2 = box.tolist()

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=3
        )

        draw.text(
            (x1, max(0, y1 - 15)),
            f"{label}: {score:.2f}",
            fill="red"
        )

        detection_count += 1

        print(
            f"Detected: {label} | Confidence: {score.item():.3f}"
        )

        print(
            f"Bounding Box: {[round(x, 2) for x in box.tolist()]}"
        )

    # Save output image
    import os

    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    image.save(OUTPUT_PATH)

    print("\nDetection completed!")
    print("Total detections:", detection_count)
    print("Output saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()