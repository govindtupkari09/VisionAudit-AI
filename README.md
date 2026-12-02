\# VisionAudit AI

\### AI-Powered PCB Dataset Auditing and Analysis Platform



\## Overview



VisionAudit AI is an AI-powered platform designed to collect, annotate, preprocess, train, and audit PCB component image datasets.



It combines Computer Vision, Deep Learning, and Agentic Retrieval-Augmented Generation (RAG) to analyze dataset quality and model training performance.



\## 1. Project Objectives



\- Collect PCB component images using Playwright.

\- Generate zero-shot annotations using Grounding DINO.

\- Store annotations in COCO JSON format.

\- Validate and preprocess images using OpenCV.

\- Build a custom PyTorch Dataset and DataLoader.

\- Train a custom CNN without a pretrained backbone.

\- Monitor training performance using TensorBoard.

\- Analyze dataset statistics using an AI-powered RAG Auditor.



\## 2. Dataset



The dataset contains 150 PCB component images across four categories.



| Category | Images |

|---|---:|

| Resistors | 40 |

| Capacitors | 40 |

| ICs | 35 |

| Connectors | 35 |

| \*\*Total\*\* | \*\*150\*\* |



Images were collected using Playwright and Bing Images.



\## 3. System Architecture



```text

Bing Images

&#x20;   |

&#x20;   v

Playwright Image Collector

&#x20;   |

&#x20;   v

PCB Dataset (150 Images)

&#x20;   |

&#x20;   v

Grounding DINO Tiny

&#x20;   |

&#x20;   v

Zero-Shot Object Detection

&#x20;   |

&#x20;   v

COCO JSON Annotations

&#x20;   |

&#x20;   v

COCO Validation

&#x20;   |

&#x20;   v

OpenCV Preprocessing

&#x20;   |

&#x20;   v

Custom PyTorch Dataset

&#x20;   |

&#x20;   v

Custom CNN Training

&#x20;   |

&#x20;   v

TensorBoard Monitoring

&#x20;   |

&#x20;   v

Agentic RAG Auditor

&#x20;   |

&#x20;   v

Dataset and Training Analysis

```



\## 4. Technology Stack



\*\*Backend\*\*

\- Python 3.11

\- FastAPI

\- Uvicorn



\*\*Computer Vision\*\*

\- OpenCV

\- Pillow

\- Grounding DINO Tiny

\- Transformers



\*\*Deep Learning\*\*

\- PyTorch

\- Torchvision

\- Custom CNN

\- CrossEntropyLoss

\- Adam Optimizer

\- ReduceLROnPlateau

\- Early Stopping



\*\*AI and RAG\*\*

\- Google Gemini API

\- Gemini 3.5 Flash Lite

\- Sentence Transformers

\- all-MiniLM-L6-v2

\- Cosine Similarity

\- Python Function Calling



\*\*Frontend\*\*

\- HTML5

\- CSS3

\- JavaScript

\- Chart.js

\- Lucide Icons



\*\*Other Tools\*\*

\- Playwright

\- COCO JSON

\- TensorBoard

\- Git and GitHub



\## 5. Project Structure



```text

VisionAudit-AI/

|

|-- backend/

|   |-- app/

|   |   |-- routers/

|   |   |   |-- auditor.py

|   |   |   |-- dataset.py

|   |   |   |-- training.py

|   |   |

|   |   |-- services/

|   |       |-- annotation.py

|   |       |-- collector.py

|   |       |-- dataset.py

|   |       |-- preprocessing.py

|   |

|   |-- audit\_reports/

|   |-- dataset/

|   |-- models/

|   |-- runs/

|   |-- tests/

|   |-- main.py

|   |-- train.py

|   |-- llm\_auditor.py

|   |-- validate\_coco.py

|   |-- requirements.txt

|

|-- frontend/

|   |-- index.html

|   |-- css/

|   |   |-- style.css

|   |   |-- responsive.css

|   |-- js/

|       |-- app.js

|       |-- charts.js

|

|-- README.md

```



\## 6. Installation and Setup



\### Prerequisites

\- Python 3.11

\- Git

\- Internet connection

\- Google Gemini API key



\### Step 1: Clone Repository



```bash

git clone YOUR\_PRIVATE\_GITHUB\_REPOSITORY\_URL

cd VisionAudit-AI

```



\### Step 2: Create Virtual Environment



```powershell

cd backend

python -m venv venv

.\\venv\\Scripts\\Activate.ps1

```



\### Step 3: Install Dependencies



```powershell

python -m pip install -r requirements.txt

python -m playwright install chromium

```



\### Step 4: Configure Gemini API



Create a `.env` file inside the backend directory.



```env

GEMINI\_API\_KEY=your\_google\_gemini\_api\_key

```



Never upload your actual API key or `.env` file to GitHub.



\### Step 5: Start Backend



Run from the backend directory:



```powershell

uvicorn main:app --reload --port 8000

```



Backend URL:



`http://localhost:8000`



Health Check:



`http://localhost:8000/api/health`



\### Step 6: Start Frontend



Open another terminal:



```powershell

cd frontend

python -m http.server 5500

```



Frontend URL:



`http://localhost:5500`



\## 7. Dataset Collection and Annotation Results



| Metric | Result |

|---|---:|

| Original Images | 150 |

| Grounding DINO Detections | 889 |

| Categories | 4 |

| Basic COCO Validation Errors | 0 |



Annotation output:



`backend/dataset/annotations/instances\_pcb.json`



\## 8. Image Preprocessing Results



Preprocessing includes:

\- Image resizing to 640 × 640.

\- Aspect-ratio preservation.

\- Padding.

\- Horizontal flipping.

\- Bounding-box coordinate transformation.



| Metric | Result |

|---|---:|

| Original Images | 150 |

| Processed Images | 300 |

| Processed Annotations | 1,778 |



Processed annotation file:



`backend/dataset/annotations/instances\_pcb\_processed.json`



\## 9. Custom CNN Training



A custom CNN was developed using PyTorch without a pretrained backbone.



\### Model Components



\- Convolutional Layers

\- Batch Normalization

\- ReLU Activation

\- Max Pooling

\- Adaptive Average Pooling

\- Fully Connected Layers

\- Dropout



\### Training Configuration



| Parameter | Value |

|---|---|

| Input Crop Size | 128 × 128 |

| Batch Size | 8 |

| Optimizer | Adam |

| Learning Rate | 0.001 |

| Loss Function | CrossEntropyLoss |

| Scheduler | ReduceLROnPlateau |

| Maximum Epochs | 15 |

| Early Stopping Patience | 4 |



\### Training Results



| Metric | Result |

|---|---:|

| Training Samples | 1,422 |

| Validation Samples | 356 |

| Final Training Accuracy | 63.92% |

| Final Validation Accuracy | 66.29% |

| Best Validation Accuracy | 67.42% |

| Best Accuracy Epoch | 12 |

| Best Validation Loss | 0.8108 |

| Best Loss Epoch | 14 |



Model checkpoint:



`backend/models/pcb\_custom\_cnn.pth`



\## 10. TensorBoard Monitoring



TensorBoard tracks:



\- Training Loss

\- Validation Loss

\- Training Accuracy

\- Validation Accuracy



Run:



```powershell

tensorboard --logdir=runs

```



Open:



`http://localhost:6006/`



Log directory:



`backend/runs/pcb\_training`



\## 11. Agentic RAG Auditor



The AI Auditor analyzes dataset information and training metrics using retrieval and Python tools.



\### Components



\- Gemini 3.5 Flash Lite

\- all-MiniLM-L6-v2

\- Sentence Transformers

\- Cosine Similarity

\- TensorBoard EventAccumulator

\- Python Function Calling



\### Dataset Analysis Tool



`analyze\_dataset()`



Analyzes:

\- Original and processed image counts.

\- Total annotations.

\- Class distribution.

\- Average bounding-box area.

\- Small bounding-box count and percentage.



\### Training Analysis Tool



`analyze\_training()`



Analyzes:

\- Training loss.

\- Validation loss.

\- Training accuracy.

\- Validation accuracy.

\- Best validation accuracy.

\- Best validation loss.



\### Example Questions



```text

Analyze the PCB dataset and identify class imbalance.



Analyze CNN training performance and explain validation accuracy.

```



The auditor uses Python tools to retrieve actual dataset and training statistics before generating responses.



\### Generated Reports



```text

backend/audit\_reports/

&#x20;   dataset\_report.json

&#x20;   training\_metrics.json

&#x20;   auditor\_responses.json

```



Two AI tool-calling demonstration scenarios were successfully executed.



\## 12. Dataset Analysis Observations



| Category | Annotations |

|---|---:|

| Connectors | 756 |

| Capacitors | 466 |

| Resistors | 438 |

| ICs | 118 |

| \*\*Total\*\* | \*\*1,778\*\* |



Additional observations:



\- Average bounding-box area: 43,493.72 pixels².

\- Bounding boxes smaller than 1,024 pixels²: 22.

\- Small bounding-box percentage: 1.24%.



\## 13. Limitations



\- Grounding DINO annotations are automatically generated pseudo-labels and require manual verification.

\- Collected images should be reviewed for relevance, duplicates, and permitted usage.

\- COCO validation performed here is basic structural validation, not a complete official COCO schema audit.

\- The CNN classifies cropped detected regions; it is not a complete object detection model.

\- Accuracy is measured against automatically generated labels, not manually verified ground truth.

\- Accuracy should not be interpreted as object detection mAP.

\- Training metrics may fluctuate between epochs.



\## 14. Future Improvements



\- Manually verify and correct annotations.

\- Improve dataset quality and class balance.

\- Add more PCB component categories.

\- Evaluate using manually verified ground-truth labels.

\- Add object detection evaluation metrics.

\- Improve dataset quality checks in the AI Auditor.

\- Connect dashboard sections to live backend APIs.



\## 15. Author



Developed as an AI and Computer Vision project demonstrating automated dataset collection, zero-shot annotation, custom CNN training, and Agentic RAG-based dataset auditing.



\*\*VisionAudit AI – Making Computer Vision Datasets More Auditable.\*\*
