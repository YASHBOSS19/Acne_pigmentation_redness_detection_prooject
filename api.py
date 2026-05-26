import os
import base64
import io
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pipeline.stage_04_geometry import RegionExtractionPipeline
from inference.ensemble_predict import predict_issue
from recommendation import recommend_product


# ---------------- Device ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ---------------- App Init ----------------
app = FastAPI(title="AI Skin Analyzer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- UI PATH (FIXED) ----------------
# 🔥 IMPORTANT: Make sure this folder contains index.html and assets/
UI_BUILD_DIR = "C:/Users/vishal/OneDrive/Vaibhav Garg Office/Desktop/skin/dist"

print("UI PATH:", UI_BUILD_DIR)
print("Exists:", os.path.isdir(UI_BUILD_DIR))

# ---------------- Initialize Heavy Model Once ----------------
region_pipeline = RegionExtractionPipeline(output_root="data/processed")


# ---------------- Core Logic ----------------
def analyze_image(image_np):
    regions = region_pipeline.process_image(image_np, name="input", save_outputs=False)
    if not regions:
        raise HTTPException(status_code=400, detail="No valid face/regions detected.")

    display_names = {
        "forehead": "Forehead",
        "left_cheek": "Left Cheek",
        "right_cheek": "Right Cheek",
        "chin": "Chin",
    }

    overall_scores = {"Acne": 0, "Redness": 0, "Pigmentation": 0}
    issue_count = {"Acne": 0, "Redness": 0, "Pigmentation": 0}
    region_results = []

    for name, region_data in regions.items():
        region = region_data["image"]
        display_name = display_names.get(name, name)

        region_tensor = transform(
            Image.fromarray(region)
        ).unsqueeze(0).to(device)

        issue, percent, _ = predict_issue(region_tensor)
        product, severity = recommend_product(issue, percent)

        region_image = Image.fromarray(region).convert("RGB")
        buffer = io.BytesIO()
        region_image.save(buffer, format="PNG")
        region_image_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

        region_results.append({
            "region": name,
            "display_name": display_name,
            "issue": issue,
            "confidence": percent,
            "severity": severity,
            "recommendation": product,
            "region_image": region_image_b64,
        })

        if issue != "Normal":
            overall_scores[issue] += percent
            issue_count[issue] += 1

    total_regions = sum(issue_count.values())

    if total_regions > 0:
        avg_scores = {
            k: (overall_scores[k] / issue_count[k]) if issue_count[k] > 0 else 0
            for k in overall_scores
        }

        dominant_issue = max(avg_scores, key=avg_scores.get)

        overall_product, overall_severity = recommend_product(
            dominant_issue,
            avg_scores[dominant_issue]
        )

        overall_result = {
            "primary_concern": dominant_issue,
            "average_score": round(avg_scores[dominant_issue], 2),
            "per_issue_avg": {k: round(v, 2) for k, v in avg_scores.items()},
            "severity": overall_severity,
            "recommendation": overall_product,
        }
    else:
        overall_result = {
            "primary_concern": "Normal",
            "average_score": 0,
            "per_issue_avg": {"Acne": 0, "Redness": 0, "Pigmentation": 0},
            "severity": "No Significant Issue",
            "recommendation": None,
        }

    return {"regions": region_results, "overall": overall_result}


# ---------------- Routes ----------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    data = await file.read()

    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    image_np = np.array(image)
    return analyze_image(image_np)


# ---------------- SPA Mount (CLEAN VERSION) ----------------
if os.path.isdir(UI_BUILD_DIR):

    app.mount(
        "/assets",
        StaticFiles(directory=os.path.join(UI_BUILD_DIR, "assets")),
        name="assets"
    )

    @app.get("/")
    def serve_root():
        return FileResponse(os.path.join(UI_BUILD_DIR, "index.html"))

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        file_path = os.path.join(UI_BUILD_DIR, full_path)
        if os.path.isfile(file_path):
            return FileResponse(file_path)
        return FileResponse(os.path.join(UI_BUILD_DIR, "index.html"))
