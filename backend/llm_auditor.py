import os
import json
import glob
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
COCO_FILE = BASE_DIR / "dataset" / "annotations" / "instances_pcb_processed.json"
LOG_DIR = BASE_DIR / "runs" / "pcb_training"

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.5-flash-lite"
if not API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

client = genai.Client(api_key=API_KEY)

print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


# -------------------------------------------------
# TOOL 1: DATASET HEALTH ANALYSIS
# -------------------------------------------------


def analyze_dataset():
    """Analyze PCB COCO annotations and dataset health."""

    with open(COCO_FILE, "r", encoding="utf-8") as f:
        coco = json.load(f)

    categories = {c["id"]: c["name"] for c in coco["categories"]}
    counts = {name: 0 for name in categories.values()}
    small_boxes = []
    total_area = 0

    for ann in coco["annotations"]:
        name = categories.get(ann["category_id"], "unknown")
        counts[name] = counts.get(name, 0) + 1

        x, y, w, h = ann["bbox"]
        area = max(0, w) * max(0, h)
        total_area += area

        if area < 1024:
            small_boxes.append({
                "annotation_id": ann["id"],
                "category": name,
                "area": round(area, 2)
            })

    total = len(coco["annotations"])
    processed_images = len(coco["images"])

    original_image_dir = BASE_DIR / "dataset" / "images"
    original_images = sum(
        1 for p in original_image_dir.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ) if original_image_dir.exists() else None

    return {
        "original_images": original_images,
        "processed_images": processed_images,
        "total_annotations": total,
        "class_distribution": counts,
        "small_box_threshold_pixels": 1024,
        "small_boxes_below_1024_pixels": len(small_boxes),
        "small_box_percentage": round(
            len(small_boxes) / total * 100, 2
        ) if total else 0,
        "small_box_examples": small_boxes[:10],
        "average_bbox_area": round(total_area / total, 2) if total else 0,
        "annotation_type": "Grounding DINO pseudo-labels"
    }
# -------------------------------------------------
# TOOL 2: TRAINING METRICS ANALYSIS
# -------------------------------------------------


def analyze_training():
    """Analyze TensorBoard training metrics."""

    event_files = glob.glob(
        str(LOG_DIR / "**" / "events.out.tfevents.*"),
        recursive=True
    )

    if not event_files:
        return {
            "error": "No TensorBoard event files found",
            "log_directory": str(LOG_DIR)
        }

    accumulator = EventAccumulator(str(LOG_DIR))
    accumulator.Reload()

    tags = accumulator.Tags().get("scalars", [])
    result = {
        "available_metrics": tags,
        "epochs_logged": 0
    }

    for tag in tags:
        values = sorted(
            accumulator.Scalars(tag),
            key=lambda item: item.step
        )

        if values:
            result[tag] = {
                "first": round(values[0].value, 4),
                "latest": round(values[-1].value, 4),
                "best": round(
                    max(v.value for v in values)
                    if "Accuracy" in tag
                    else min(v.value for v in values),
                    4
                ),
                "steps": len(values),
                "latest_step": values[-1].step
            }
            result["epochs_logged"] = max(
                result["epochs_logged"], len(values)
            )

    val_acc = result.get("Accuracy/Validation")
    val_loss = result.get("Loss/Validation")

    if val_acc:
        result["best_validation_accuracy"] = val_acc["best"]

    if val_loss:
        result["best_validation_loss"] = val_loss["best"]

    return result
# -------------------------------------------------
# RAG DOCUMENT CREATION
# -------------------------------------------------

def build_knowledge_base():
    dataset_report = analyze_dataset()
    training_report = analyze_training()

    documents = [
        "VisionAudit AI PCB dataset report: " + json.dumps(dataset_report),
        "VisionAudit AI custom CNN training report: " + json.dumps(training_report),
        "The PCB dataset contains four classes: resistors, capacitors, integrated circuits and connectors.",
        "The custom CNN classifies individual PCB component image crops using a 128 by 128 input.",
        "Small bounding boxes are defined in this auditor as boxes with area below 1024 square pixels.",
        "Training labels are generated by Grounding DINO pseudo-annotations and are not manually verified ground truth."
    ]

    embeddings = embedding_model.encode(documents)
    return documents, embeddings


def retrieve_context(question, documents, embeddings, top_k=3):
    query_embedding = embedding_model.encode([question])
    scores = cosine_similarity(query_embedding, embeddings)[0]
    indexes = scores.argsort()[-top_k:][::-1]

    return "\n".join(
        documents[i] for i in indexes
    )


# -------------------------------------------------
# GEMINI AGENT
# -------------------------------------------------

def ask_auditor(question):
    documents, embeddings = build_knowledge_base()
    context = retrieve_context(question, documents, embeddings)

    prompt = f"""
You are VisionAudit AI, an expert PCB dataset and model training auditor.

Use the retrieved project context:
{context}

User question:
{question}

Instructions:
- Use analyze_dataset for dataset health questions.
- Use analyze_training for training questions.
- Use both tools when required.
- Never invent metrics or tool results.
- Explain findings clearly.
- Remember that Grounding DINO annotations are pseudo-labels.
"""

    chat = client.chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(
            tools=[analyze_dataset, analyze_training],
            temperature=0.2
        )
    )

    response = chat.send_message(prompt)

    print("\n========== GEMINI TOOL CALL DEBUG ==========")

    for candidate in response.candidates:
        for part in candidate.content.parts:
            if part.function_call:
                print(f"Tool Called: {part.function_call.name}")
                print(f"Arguments: {part.function_call.args}")

    print("============================================\n")

    return response.text# -------------------------------------------------
# DEMO: TWO TOOL-CALLING SCENARIOS
# -------------------------------------------------


# -------------------------------------------------
# DEMO: TWO TOOL-CALLING SCENARIOS + JSON REPORTS
# -------------------------------------------------

def save_json_report(filename, data):
    report_dir = BASE_DIR / "audit_reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    output_path = report_dir / filename

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"Report saved: {output_path}")
    return output_path


if __name__ == "__main__":
    print("\n========== VISIONAUDIT AI AUDITOR ==========")

    dataset_report = analyze_dataset()
    training_report = analyze_training()

    save_json_report("dataset_report.json", dataset_report)
    save_json_report("training_metrics.json", training_report)

    questions = [
        "Analyze my PCB dataset health. Show class distribution and identify small bounding boxes.",
        "Analyze my CNN training performance. Explain training loss, validation loss and accuracy."
    ]

    responses = []

    for number, question in enumerate(questions, start=1):
        print(f"\n========== SCENARIO {number} ==========")
        print("Question:", question)

        try:
            answer = ask_auditor(question)
            print("\nAI Auditor Answer:\n", answer)

            responses.append({
                "scenario": number,
                "question": question,
                "answer": answer,
                "status": "success"
            })

        except Exception as error:
            print("\nAuditor Error:", str(error))

            responses.append({
                "scenario": number,
                "question": question,
                "error": str(error),
                "status": "failed"
            })

    save_json_report("auditor_responses.json", responses)

    print("\n========== AUDITOR DEMO COMPLETED ==========")
