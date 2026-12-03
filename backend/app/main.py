"""FastAPI backend.   Run:  uvicorn app.main:app --reload --port 8000"""
import io
import os
import torch
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .model import MultimodalFakeNewsModel, LABELS
from .dataset import get_processor
from . import evidence, explain

CKPT = os.getenv("CKPT", "checkpoints/fusion.pt")
FRONTEND = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")

app = FastAPI(title="Multimodal Fake News Detection")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

device = "cuda" if torch.cuda.is_available() else "cpu"
model, trained = None, False


@app.on_event("startup")
def load():
    global model, trained
    model = MultimodalFakeNewsModel(mode="fusion").to(device)
    if os.path.exists(CKPT):
        ck = torch.load(CKPT, map_location=device)
        model.load_state_dict(ck["state"])
        trained = True
    model.eval()


def zero_shot_probs(sim: float, cues):
    """Fallback when no trained checkpoint exists: heuristic from CLIP similarity + language cues."""
    fake = 0.15 + (0.5 if sim < 0.20 else 0.25 if sim < 0.25 else 0.0) + 0.1 * min(len(cues), 3)
    unc = 0.25 if 0.20 <= sim < 0.27 else 0.1
    fake = min(fake, 0.9)
    real = max(0.05, 1 - fake - unc)
    s = real + fake + unc
    return [real / s, fake / s, unc / s]


@app.get("/api/health")
def health():
    return {"status": "ok", "trained_checkpoint": trained, "device": device}


@app.post("/api/predict")
async def predict(text: str = Form(...), image: UploadFile = File(...)):
    raw = await image.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file")
    if not text.strip():
        raise HTTPException(400, "Text is empty")

    enc = get_processor()(text=[text], images=img, return_tensors="pt",
                          padding="max_length", truncation=True, max_length=77)
    with torch.no_grad():
        logits, sim = model(enc["input_ids"].to(device), enc["attention_mask"].to(device),
                            enc["pixel_values"].to(device))
    sim = float(sim[0])
    cues = explain.linguistic_cues(text)
    probs_list = torch.softmax(logits[0], -1).tolist() if trained else zero_shot_probs(sim, cues)
    probs = {l: round(p, 4) for l, p in zip(LABELS, probs_list)}
    label = max(probs, key=probs.get)

    ev = evidence.retrieve(text)
    text_exp = explain.vlm_explanation(text, raw, image.content_type or "image/jpeg", label, ev) \
        or explain.signal_explanation(label, probs, sim, cues, ev)
    return {
        "label": label, "probabilities": probs,
        "image_text_similarity": round(sim, 4),
        "consistency": explain.consistency_label(sim),
        "language_cues": cues, "evidence": ev, "explanation": text_exp,
        "model_note": None if trained else
        "No trained checkpoint found - using zero-shot CLIP heuristic. Train the model for real predictions.",
    }


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND, "index.html"))


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
