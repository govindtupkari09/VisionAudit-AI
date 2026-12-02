from app.services.collector import collect_pcb_dataset
from app.services.annotation import annotate_dataset


def main():
    print("\n========================================")
    print("VISIONAUDIT AI - COMPLETE PIPELINE")
    print("========================================")

    # Step 1: Collect PCB component images
    print("\n[STEP 1] Starting image collection...")
    collect_pcb_dataset()

    # Step 2: Generate Grounding DINO annotations
    print("\n[STEP 2] Starting image annotation...")
    result = annotate_dataset()

    print("\n========================================")
    print("PIPELINE COMPLETED")
    print("========================================")
    print(f"Images processed: {result['images']}")
    print(f"Total detections: {result['annotations']}")
    print(f"COCO JSON: {result['output']}")


if __name__ == "__main__":
    main()
