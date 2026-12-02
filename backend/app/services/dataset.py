import os
import json
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

class PCBDataset(Dataset):
    def __init__(self, annotation_file, image_dir):
        with open(annotation_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.image_dir = image_dir
        self.images = {img["id"]: img for img in coco["images"]}
        self.categories = coco["categories"]
        self.category_map = {
            cat["id"]: i for i, cat in enumerate(self.categories)
        }
        self.samples = []

        for ann in coco["annotations"]:
            self.samples.append(ann)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ann = self.samples[index]
        image_info = self.images[ann["image_id"]]

        path = os.path.join(self.image_dir, image_info["file_name"])
        image = cv2.imread(path)

        if image is None:
            raise FileNotFoundError(path)

        x, y, w, h = ann["bbox"]
        height, width = image.shape[:2]

        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(width, int(x + w))
        y2 = min(height, int(y + h))

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            crop = image

        crop = cv2.resize(crop, (128, 128))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        tensor = torch.from_numpy(crop).float()
        tensor = tensor.permute(2, 0, 1) / 255.0

        label = torch.tensor(
            self.category_map[ann["category_id"]],
            dtype=torch.long
        )

        return tensor, label


if __name__ == "__main__":
    BASE_DIR = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../")
    )

    annotation_file = os.path.join(
        BASE_DIR, "dataset", "annotations",
        "instances_pcb_processed.json"
    )
    image_dir = os.path.join(BASE_DIR, "dataset", "processed")

    dataset = PCBDataset(annotation_file, image_dir)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    images, labels = next(iter(loader))

    print("Total samples:", len(dataset))
    print("Image batch shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Crop Dataset working successfully!")
