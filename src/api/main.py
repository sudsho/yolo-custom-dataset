"""FastAPI service that wraps the trained YOLOv5 PPE detector.

Endpoints:
  GET  /health              -> ok
  POST /detect              -> json list of bboxes
  POST /detect_image        -> annotated image (jpeg)
"""
import io
import os
from typing import List

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import BaseModel

from src.predict import load_model, predict


WEIGHTS = os.environ.get("PPE_WEIGHTS", "runs/train/ppe-exp/weights/best.pt")
YOLOV5_DIR = os.environ.get("PPE_YOLOV5_DIR", "yolov5")
CONF = float(os.environ.get("PPE_CONF", "0.25"))
IOU = float(os.environ.get("PPE_IOU", "0.45"))

app = FastAPI(title="ppe-detection", version="0.1.0")


class Box(BaseModel):
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    confidence: float
    cls: int
    name: str


class DetectResponse(BaseModel):
    n: int
    boxes: List[Box]


# lazy-load on first request so app starts even without weights at boot
_MODEL = {}


def _get_model():
    if "m" not in _MODEL:
        try:
            _MODEL["m"] = load_model(WEIGHTS, YOLOV5_DIR)
        except Exception as e:
            # don't poison the cache on failure -- next request can retry
            raise HTTPException(503, f"model load failed: {e}")
    return _MODEL["m"]


@app.get("/health")
def health():
    return {"status": "ok"}


def _read_image(upload: UploadFile) -> np.ndarray:
    if upload.content_type not in {"image/jpeg", "image/jpg", "image/png"}:
        raise HTTPException(415, f"unsupported content-type: {upload.content_type}")
    raw = upload.file.read()
    if not raw:
        raise HTTPException(400, "empty file")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"could not decode image: {e}")
    return np.array(img)


@app.post("/detect", response_model=DetectResponse)
def detect(file: UploadFile = File(...)):
    img = _read_image(file)
    model = _get_model()
    df, _ = predict(model, img, conf=CONF, iou=IOU)
    boxes = [
        Box(
            xmin=float(r.xmin), ymin=float(r.ymin),
            xmax=float(r.xmax), ymax=float(r.ymax),
            confidence=float(r.confidence),
            cls=int(r["class"]),
            name=str(r["name"]),
        )
        for _, r in df.iterrows()
    ]
    return DetectResponse(n=len(boxes), boxes=boxes)


@app.post("/detect_image")
def detect_image(file: UploadFile = File(...)):
    img = _read_image(file)
    model = _get_model()
    _, results = predict(model, img, conf=CONF, iou=IOU)
    results.render()
    out = Image.fromarray(results.ims[0])
    buf = io.BytesIO()
    out.save(buf, format="JPEG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/jpeg")
