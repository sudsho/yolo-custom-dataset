"""api endpoint smoke tests (no real model loading)."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def client(monkeypatch):
    # patch out the model load + predict to avoid needing weights / yolov5 dir.
    import src.api.main as api

    class FakeResults:
        def __init__(self):
            self.ims = [np.zeros((10, 10, 3), dtype=np.uint8)]

        def render(self):
            pass

    def fake_load_model(*a, **kw):
        return object()

    def fake_predict(model, img, conf, iou):
        import pandas as pd
        df = pd.DataFrame([
            {"xmin": 1, "ymin": 1, "xmax": 5, "ymax": 5, "confidence": 0.9, "class": 0, "name": "helmet"},
        ])
        return df, FakeResults()

    monkeypatch.setattr(api, "load_model", fake_load_model)
    monkeypatch.setattr(api, "predict", fake_predict)
    api._MODEL.clear()
    return TestClient(api.app)


def _png_bytes():
    arr = np.zeros((10, 10, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_detect_returns_boxes(client):
    files = {"file": ("a.png", _png_bytes(), "image/png")}
    r = client.post("/detect", files=files)
    assert r.status_code == 200
    data = r.json()
    assert data["n"] == 1
    assert data["boxes"][0]["name"] == "helmet"


def test_detect_image_jpeg(client):
    files = {"file": ("a.png", _png_bytes(), "image/png")}
    r = client.post("/detect_image", files=files)
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"


def test_detect_rejects_text(client):
    files = {"file": ("a.txt", b"not an image", "text/plain")}
    r = client.post("/detect", files=files)
    assert r.status_code == 415


def test_detect_rejects_empty(client):
    files = {"file": ("a.png", b"", "image/png")}
    r = client.post("/detect", files=files)
    assert r.status_code == 400
