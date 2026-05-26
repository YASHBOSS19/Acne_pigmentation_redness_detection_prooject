# 🩺 AI Skin Condition Analyzer & Skincare Recommendation System

An advanced, end-to-end deep learning framework designed to detect, analyze, and map regional skin concerns—specifically **Acne**, **Redness**, and **Pigmentation**—using state-of-the-art computer vision models and geometric facial mapping. The system automatically recommends targeted dermatological products based on calculated severity scores.

---

## 🌟 Key Features

*   **⚡ Multi-Stage Geometry Pipeline**: Uses MediaPipe FaceMesh to segment the face into four non-overlapping, anatomically distinct regions: **Forehead**, **Left Cheek**, **Right Cheek**, and **Chin**.
*   **🧠 Deep Learning Ensemble Classifier**:
    *   **ConvNeXt-Tiny**: Optimised for binary classification of **Redness** with custom classification heads.
    *   **EfficientNet-B4**: Employed for fine-grained classification between **Acne** and **Pigmentation**.
*   **🔍 Explainable AI (XAI) via Grad-CAM**: Generates class activation maps highlighting exact visual hotspot overlays and draws bounding boxes around detected regions of concern.
*   **📊 Dynamic Skincare Recommendation Engine**: Maps the detected concern and its severity (*Mild, Moderate, Severe*) to a curated list of active medicated products from an Excel-based database.
*   **💻 Dual Interface Options**:
    *   **Streamlit Web Application**: An interactive dashboard supporting photo uploads, real-time webcam captures, visual hotspot drawings, and issue distribution graphs.
    *   **FastAPI REST Service**: Production-ready backend supporting asynchronous uploads, CORS middleware, base64-encoded responses, and full SPA routing.

---

## 📐 System Architecture & Data Flow

Below is the step-by-step pipeline executed when a full-face image is uploaded:

```mermaid
graph TD
    A[Raw Image Upload / Camera] --> B[Stage 1: Image Loader & Normalization]
    B --> C[Stage 2: Face Detection & Cropping]
    C --> D[Stage 3: Skin Semantic Segmentation Masking]
    D --> E[Stage 4: MediaPipe FaceMesh Landmark Alignment]
    E --> F[Geometric Region Extraction: Forehead, Cheeks, Chin]
    F --> G[Deep Learning Ensemble Inference]
    
    subgraph DL Ensemble Inference
        G --> H{Redness ConvNeXt-Tiny > 0.60?}
        H -- Yes --> I[Redness Flagged]
        H -- No --> J{Acne vs. Pigmentation EfficientNet-B4}
        J -- Acne > 0.60 --> K[Acne Flagged]
        J -- Pigmentation > 0.60 --> L[Pigmentation Flagged]
        J -- Below 0.60 --> M[Skin Normal / Healthy]
    end
    
    I & K & L --> N[Grad-CAM Hotspot Activation Extraction]
    N --> O[Hotspot Bounding Box Generation]
    I & K & L --> P[Skincare Recommendation Engine]
    P --> Q[Excel-based Product Match & Severity Scaling]
    O & Q --> R[Interactive UI / API Response Render]
    M --> R
```

---

## 📁 Repository Structure

The project is structured modularly following standard machine learning and engineering practices:

```text
acne_pigmentation_redness_detector/
├── pipeline/                             # Facial Processing & Segmentations Pipeline
│   ├── __init__.py
│   ├── stage_01_loader.py                # Image loading, metadata parsing & resizing
│   ├── stage_02_face_detect.py           # Face detection & bounding box cropping
│   ├── stage_03_segmentation.py          # Skin semantic segmentation mask builder
│   ├── stage_04_geometry.py              # MediaPipe FaceMesh & Regional ROI extraction
│   └── run_pipeline.py                   # Stage runner/orchestrator
│
├── model/                                # Explainable AI & Visualization Models
│   ├── __init__.py
│   ├── face_detect.py                    # Face detection routines
│   ├── region_split.py                   # Custom region boundary configurations
│   ├── gradcam_binary.py                 # Grad-CAM Class Activation Maps generator
│   └── draw_boxes.py                     # Bounding box & bounding region visualizers
│
├── models/                               # Pretrained Model Weights (.pth)
│   ├── redness_model.pth                 # ConvNeXt-Tiny weights
│   └── acne_pigmentation_model.pth       # EfficientNet-B4 weights
│
├── inference/                            # Inference & Ensemble Predictions
│   ├── __init__.py
│   ├── ensemble_predict.py               # Two-stage classification decision pipeline
│   └── thresholds.py                     # Configurable prediction confidence parameters
│
├── training/                             # Model Training Scripts
│   └── train_binary.py                   # Binary training loops & model exporters
│
├── data/                                 # Runtime Data Directories
│   └── processed/                        # Output folder for cropped regions
│
├── recommendation.py                     # Excel-based Skincare Recommendation Logic
├── Medicated_Redness_Pigmentation_Product_list.xlsx # Skincare recommendation dataset
├── app.py                                # Streamlit Web UI Dashboard
├── api.py                                # FastAPI Service (REST API + SPA Mount)
├── requirements.txt                      # Project Dependencies list
└── run_ui_and_api.ps1                    # Unified PowerShell start script
```

---

## ⚙️ Detailed Pipeline Stages

### Stage 1: Load and Resize (`stage_01_loader.py`)
Responsible for reading high-resolution image files, handling rotation/exif orientations automatically, and normalizing dimensions to a consistent resolution (default width: 1024px) for optimized processing times.

### Stage 2: Face Detection & Crop (`stage_02_face_detect.py`)
Utilizes ultra-fast face detectors to identify the location of the face within the image, cropping out background clutter to isolate the face bounding box.

### Stage 3: Skin Segmentation (`stage_03_segmentation.py`)
Generates a binary semantic segmentation mask isolating actual human skin from facial hair, eyes, eyebrows, mouth, and hair. This ensures skin concerns are only evaluated on skin tissue.

### Stage 4: Geometric Region Extraction (`stage_04_geometry.py`)
Applies standard **MediaPipe FaceMesh** (468 3D landmarks) to map coordinate points onto the face. The pipeline maps these coordinates to anatomical regions using index vertices:
*   **Forehead**: Landmark polygon bounding upper-middle face.
*   **Left / Right Cheeks**: Landmark polygons bounding left/right facial cheek regions.
*   **Chin**: Bottom vertical bounds of the face.

Each region is intersected with the skin mask, cropped, and passed individually to the model classifiers.

---

## 🧠 Deep Learning Ensemble Models

The core diagnostic uses a two-stage classifier built on top of PyTorch:

| Model Architecture | Target Concern | Classification Head | Weights |
| :--- | :--- | :--- | :--- |
| **ConvNeXt-Tiny** | Redness vs. Other | Binary Out (2 classes) | Custom trained (`models/redness_model.pth`) |
| **EfficientNet-B4** | Acne vs. Pigmentation | Multiclass/Binary (2 classes) | Custom trained (`models/acne_pigmentation_model.pth`) |

### Inference Decision Logic
1.  The crop is passed through the **Redness model** first.
2.  If the predicted probability of Redness is greater than `THRESHOLD` (configured in `inference/thresholds.py` as `0.60`), the system immediately classifies it as **Redness**.
3.  If redness is not dominant, the crop is forwarded to the **EfficientNet-B4 model** to classify **Acne** vs. **Pigmentation**.
4.  If the top confidence score exceeds `0.60`, the region is labeled with the higher concern; otherwise, it is diagnosed as **Normal/Healthy**.

---

## 💊 Recommendation Engine

Skincare advice is not hardcoded. The application queries a database from `Medicated_Redness_Pigmentation_Product_list.xlsx`. 
*   **Severity Calculations**:
    *   `Confidence <= 20%`: *No Significant Issue* (Normal)
    *   `21% - 40%`: *Mild*
    *   `41% - 70%`: *Moderate*
    *   `> 70%`: *Severe*
*   **Product Matching**: The engine dynamically matches the primary concern (Acne, Redness, Pigmentation) and the calculated severity level to filter suitable medicated creams, gels, or serums. It retrieves:
    *   Product Name
    *   Manufacturer/Company
    *   Medication Type (e.g. Rx, OTC, Medicated Cosmetics)
    *   Direct URL/Product Link

---

## 🚀 Getting Started

### 📋 Prerequisites
Ensure Python `3.9` or `3.10` is installed on your system.

### 🔌 Installation
1.  **Clone the workspace** and navigate to the project directory:
    ```bash
    cd c:/Projects/acne_pigmentation_redness_detector
    ```

2.  **Set up a Virtual Environment** and activate it:
    ```powershell
    # Windows PowerShell
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Confirm Model Weights**:
    Ensure the following weight files exist in your `models/` directory:
    *   `models/redness_model.pth`
    *   `models/acne_pigmentation_model.pth`

---

## 🖥️ Running the Applications

You can run the system in two different ways depending on your use case:

### Option A: Streamlit Interactive UI (Recommended for local evaluation)
Streamlit launches a rich, intuitive, and responsive browser UI where users can upload pictures, trigger the analysis pipeline, and view visual overlays.

```bash
streamlit run app.py
```
*The Streamlit dashboard will be served at [http://localhost:8501](http://localhost:8501).*

---

### Option B: FastAPI Backend + SPA Client (Production-ready)
FastAPI provides a high-performance REST API wrapper. It is configured to run the FastAPI server and optionally host compiled static Single Page Applications (SPA) like React, Vue, or Vite builds.

To start the API standalone:
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

To run the unified launch script that automatically builds a React/Vite SPA located in an external directory, overrides the build environment variable, and starts uvicorn:
```powershell
./run_ui_and_api.ps1 -UiPath "C:\path\to\your\frontend" -Port 8000
```
*The FastAPI REST API and SPA will be available at [http://localhost:8000](http://localhost:8000).*

---

## 🛠️ Configuration & Customization

*   **Adjusting Thresholds**: You can tune classification sensitivities by editing `inference/thresholds.py`:
    ```python
    THRESHOLD = 0.6  # Adjust redness detection sensitivity
    ```
*   **Adding New Skincare Products**: Open `Medicated_Redness_Pigmentation_Product_list.xlsx` in Excel or any sheet reader, and add products with columns representing:
    *   `Primary Concern` (Values: Acne, Redness, Pigmentation)
    *   `Severity` (Values: Mild, Moderate, Severe)
    *   `Product Name`, `Company`, `Medication Type`, and `URL`.

---

## ⚠️ Disclaimer

*This application is an AI-based preliminary skin analysis helper. It is not a certified medical diagnostic tool. The recommendations provided are purely based on statistical matching with active cosmetic and skincare databases. Please consult a registered dermatologist or medical practitioner for professional skincare advice and prescription treatments.*
