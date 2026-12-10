"""Food-101 classifier service.
GET  /accuracy -> metrics.json of the model in this image
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io, json, os
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms

HERE = Path(__file__).parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", HERE / "model"))
torch.set_num_threads(2)

METRICS = json.load(open(MODEL_DIR / "metrics.json"))
ck = torch.load(MODEL_DIR / "model.pt", map_location="cpu")
CLASSES = ck["classes"]
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ck["state_dict"])
model.eval()
del ck

TF = transforms.Compose([
    transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

app = FastAPI(title="Food-101 classifier (FA23-BCS-147)")
FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        im = Image.open(io.BytesIO(await image.read()))
        im.draft("RGB", (192, 192))
        x = TF(im.convert("RGB")).unsqueeze(0)
    except Exception:
        raise HTTPException(status_code=400, detail="could not read image")
    with torch.inference_mode():
        prob = torch.softmax(model(x), dim=1)[0]
    conf, idx = prob.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}


@app.get("/")
def root():
    return {"service": "food101", "endpoints": ["/accuracy", "/predict"], **accuracy()}
