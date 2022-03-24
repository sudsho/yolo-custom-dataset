"""tests for src.utils."""
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils import load_yaml, ensure_dir, draw_boxes, CLASS_COLORS


def test_ensure_dir_creates(tmp_path):
    p = tmp_path / "nested" / "leaf"
    out = ensure_dir(p)
    assert p.exists()
    assert p.is_dir()
    # idempotent
    ensure_dir(p)
    assert out == p


def test_load_yaml(tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text("a: 1\nb: hi\n")
    cfg = load_yaml(str(p))
    assert cfg == {"a": 1, "b": "hi"}


def test_class_colors_are_bgr_triples():
    for k, v in CLASS_COLORS.items():
        assert isinstance(k, int)
        assert len(v) == 3
        for c in v:
            assert 0 <= c <= 255


def test_draw_boxes_no_crash():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    df = pd.DataFrame([
        {"xmin": 10, "ymin": 10, "xmax": 30, "ymax": 30, "confidence": 0.9, "class": 0, "name": "helmet"},
        {"xmin": 50, "ymin": 50, "xmax": 80, "ymax": 90, "confidence": 0.7, "class": 4, "name": "person"},
    ])
    names = {0: "helmet", 4: "person"}
    out = draw_boxes(img, df, names)
    assert out.shape == img.shape
    # at least some pixels were drawn
    assert (out != img).any()
