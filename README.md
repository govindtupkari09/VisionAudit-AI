# VisionAudit AI
### AI-Powered PCB Dataset Auditing and Analysis Platform

VisionAudit AI is an AI-powered platform designed to collect, annotate, preprocess, train, and audit PCB component image datasets using Computer Vision, Deep Learning, and Agentic Retrieval-Augmented Generation (RAG).

The platform combines Grounding DINO for zero-shot object annotation, a custom PyTorch CNN for component classification, and Google Gemini-powered AI auditing to analyze dataset quality and model training performance.

---

## 1. Project Objectives

- Automatically collect PCB component images using Playwright.
- Generate object annotations using Grounding DINO.
- Store annotations in COCO JSON format.
- Validate and preprocess image datasets using OpenCV.
- Build a custom PyTorch Dataset and DataLoader.
- Train a custom CNN without pretrained backbones.
- Monitor model performance using TensorBoard.
- Build an AI-powered dataset auditor using RAG and Gemini function calling.
- Analyze dataset quality, class distribution, bounding box statistics, and training metrics.

---

## 2. Dataset

The project contains 150 collected PCB component images across four categories.

| Category | Images |
|---|---:|
| Resistors | 40 |
| Capacitors | 40 |
| ICs | 35 |
| Connectors | 35 |
| **Total** | **150** |

### Image Collection
- Tool: Playwright
- Image source: Bing Images
- Target: High-resolution PCB component images.

### Annotation
- Model: Grounding DINO Tiny
- Hugging Face model: `IDEA-Research/grounding-dino-tiny`
- Annotation format: COCO JSON
- Total images processed: 150
- Total detections: 889

The generated annotations are pseudo-labels and should be manually reviewed before being treated as ground truth.

---

## 3. System Architecture

### Data Collection
Playwright automates image searching and downloading for the four PCB component categories.

### Object Annotation
Grounding DINO performs zero-shot object detection and generates bounding boxes for PCB components.

### Dataset Validation
COCO JSON annotations are checked for basic structural consistency, including image, category, and annotation information.

### Image Preprocessing
OpenCV is used for:
- Image resizing to 640 × 640.
- Aspect-ratio preservation.
- Padding.
- Horizontal flipping.
- Bounding-box transformation.

### Deep Learning
A custom CNN is implemented using PyTorch.

### AI Auditor
The auditor combines:
- Sentence Transformers for text embeddings.
- Cosine similarity for context retrieval.
- Google Gemini API for natural-language reasoning.
- Python tools for dataset and training metric analysis.
- TensorBoard event logs for training performance analysis.

---

## 4. Technology Stack

### Programming
- Python 3.11

### Computer Vision
- OpenCV
- Pillow
- Grounding DINO
- Playwright

### Deep Learning
- PyTorch
- Torchvision
- Custom CNN
- Custom Dataset
- DataLoader
- CrossEntropyLoss
- Adam Optimizer
- ReduceLROnPlateau Scheduler

### AI and RAG
- Google Gemini API
- Google GenAI SDK
- Sentence Transformers
- all-MiniLM-L6-v2
- Cosine Similarity
- Agentic Function Calling

### Backend
- FastAPI
- Uvicorn
- Python

### Frontend
- HTML5
- CSS3
- JavaScript
- Chart.js
- Lucide Icons

### Monitoring
- TensorBoard

### Development Tools
- Visual Studio Code
- Git
- GitHub
- PowerShell

---

## 5. Project Structure

```text
VisionAudit-AI/
│
├── backend/
│   │
│   ├── app/
│   │   ├── routers/
│   │   │   ├── auditor.py
│   │   │   ├── dataset.py
│   │   │   └── training.py
│   │   │
│   │   └── services/
│   │       ├── annotation.py
│   │       ├── collector.py
│   │       ├── dataset.py
│   │       └── preprocessing.py
│   │
│   ├── dataset/
│   │   ├── images/
│   │   ├── annotations/
│   │   └── processed/
│   │
│   ├── models/
│   ├── runs/
│   ├── audit_reports/
│   │
│   ├── collect_and_annotate.py
│   ├── validate_coco.py
│   ├── train.py
│   ├── llm_auditor.py
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── index.html
│   ├── css/
│   │   ├── style.css
│   │   └── responsive.css
│   └── js/
│       ├── app.js
│       └── charts.js
│
├── .gitignore
└── README.md
```

---

## 6. Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Visual Studio Code
- Google Gemini API Key

### Step 1: Clone Repository

```bash
git clone https://github.com/govindtupkari09/VisionAudit-AI.git

cd VisionAudit-AI
```

### Step 2: Create Virtual Environment

```bash
cd backend

python -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

Install Playwright Chromium:

```bash
python -m playwright install chromium
```

For CPU-specific PyTorch installation, use the compatible PyTorch installation command if required by your environment.

### Step 4: Configure Gemini API

Create a `.env` file inside the backend directory.

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never upload your actual API key or `.env` file to GitHub.

### Step 5: Start Backend

```bash
uvicorn main:app --reload --port 8000
```

Backend URL:

```text
http://localhost:8000
```

Health endpoint:

```text
http://localhost:8000/api/health
```

### Step 6: Start Frontend

Open another terminal:

```bash
cd frontend

python -m http.server 5500
```

Open:

```text
http://localhost:5500
```

---

## 7. Dataset Pipeline

Run the combined collection and annotation pipeline from the backend directory:

```bash
python collect_and_annotate.py
```

This executes:

1. PCB image collection.
2. Grounding DINO annotation.
3. COCO JSON generation.

**Note:** Running this script again will repeat image collection and annotation.

### Validate COCO Dataset

```bash
python validate_coco.py
```

Recorded validation result:

```text
Images: 150
Annotations: 889
Categories: 4
Validation errors: 0

COCO JSON validation passed!
```

This is a basic structural validation, not a complete official COCO evaluation.

---

## 8. Image Preprocessing

The preprocessing pipeline performs:

- Image resizing.
- Aspect-ratio preservation.
- Padding.
- Horizontal flip augmentation.
- Bounding-box coordinate transformation.

Recorded output:

| Metric | Result |
|---|---:|
| Original Images | 150 |
| Processed Images | 300 |
| Original Annotations | 889 |
| Processed Annotations | 1778 |
| Image Resolution | 640 × 640 |

---

## 9. Custom CNN Model Training

The project uses a custom CNN architecture built from scratch using PyTorch.

### Architecture

- Convolutional Layers
- Batch Normalization
- ReLU Activation
- Max Pooling
- Adaptive Average Pooling
- Fully Connected Layers
- Dropout
- Four-class output layer

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Scheduler | ReduceLROnPlateau |
| Maximum Epochs | 15 |
| Early Stopping Patience | 4 |
| Batch Size | 8 |

### Recorded Training Results

| Metric | Result |
|---|---:|
| Training Samples | 1422 |
| Validation Samples | 356 |
| Final Training Accuracy | 63.92% |
| Final Validation Accuracy | 66.29% |
| Best Validation Accuracy | 67.42% |
| Best Validation Loss | 0.8108 |

Best validation accuracy was achieved at Epoch 12.

These results represent classification performance on crops derived from automatically generated pseudo-labels. They should not be interpreted as object detection mAP or verified real-world accuracy.

### Model Output

```text
models/pcb_custom_cnn.pth
```

---

## 10. TensorBoard Monitoring

TensorBoard is used to monitor training performance.

Run:

```bash
tensorboard --logdir=runs
```

Open:

```text
http://localhost:6006/
```

Recorded metrics:

- Training Loss
- Validation Loss
- Training Accuracy
- Validation Accuracy

---

## 11. AI-Powered Dataset Auditor

VisionAudit AI includes an AI-powered auditing module using Google Gemini and Retrieval-Augmented Generation.

### Main Components

**1. Knowledge Base**

The system creates knowledge documents from:
- Dataset analysis.
- Class distribution.
- Bounding box statistics.
- Training metrics.
- Annotation information.

**2. Embedding Generation**

Sentence Transformers generates text embeddings using:

```text
all-MiniLM-L6-v2
```

**3. Context Retrieval**

Cosine similarity retrieves relevant information from the knowledge base.

**4. Python Analysis Tools**

The auditor provides Python tools to analyze:
- Dataset statistics.
- Class imbalance.
- Small bounding boxes.
- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.

**5. Gemini Function Calling**

Google Gemini can invoke the available Python analysis tools to answer natural-language questions using actual project data.

### Demo Scenario 1: Dataset Health Analysis

Example question:

```text
Analyze the PCB dataset and identify class imbalance
and potential annotation quality issues.
```

Recorded dataset statistics:

```text
Original Images: 150
Processed Images: 300
Total Annotations: 1778

Connectors: 756
Capacitors: 466
Resistors: 438
ICs: 118

Small Bounding Boxes: 22
Small Box Percentage: 1.24%
```

### Demo Scenario 2: Training Performance Analysis

Example question:

```text
Analyze the CNN training performance and
explain the validation accuracy and loss trends.
```

Recorded results:

```text
Initial Training Accuracy: 49.02%
Final Training Accuracy: 63.92%

Initial Validation Accuracy: 51.69%
Final Validation Accuracy: 66.29%

Best Validation Accuracy: 67.42%

Initial Training Loss: 1.1460
Final Training Loss: 0.8534

Initial Validation Loss: 1.0954
Final Validation Loss: 0.8482
```

The auditor uses actual TensorBoard metrics to explain model performance.

---

## 12. Generated Artifacts

The project generates the following files during execution:

| Artifact | Location |
|---|---|
| Original COCO Annotations | `dataset/annotations/instances_pcb.json` |
| Processed COCO Annotations | `dataset/annotations/instances_pcb_processed.json` |
| Trained CNN Model | `models/pcb_custom_cnn.pth` |
| TensorBoard Logs | `runs/pcb_training/` |
| Dataset Audit Report | `audit_reports/dataset_report.json` |
| Training Metrics Report | `audit_reports/training_metrics.json` |
| Auditor Responses | `audit_reports/auditor_responses.json` |

Dataset images, trained weights, and TensorBoard logs are generated locally and are excluded from Git using `.gitignore`.

---

## 13. Future Enhancements

- Manual verification of pseudo-label annotations.
- Improved dataset balancing.
- More PCB component categories.
- Improved CNN architecture and model evaluation.
- Persistent vector database integration.
- Advanced RAG retrieval.
- Real-time image auditing.
- Complete frontend and backend integration.
- Deployment on AWS.

---

## 14. Important Limitations

- Grounding DINO annotations are automatically generated pseudo-labels and require manual review.
- The dataset was collected from image search results and requires relevance and quality verification.
- CNN metrics are based on pseudo-labeled image crops.
- The reported classification accuracy is not object detection mAP.
- The current RAG knowledge base uses in-memory embedding retrieval rather than a persistent vector database.
- Some frontend dashboard elements are illustrative and may not represent live backend data.

---

## 15. Author

**Govind Tupkari**

AI Engineer | Generative AI | Computer Vision | RAG | Agentic AI

GitHub: https://github.com/govindtupkari09

Portfolio: https://govindtupkari09.github.io/govind-the-series/

---

**VisionAudit AI — Intelligent Dataset Auditing with Computer Vision and Agentic AI.**