"""tests for src.coco_convert."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from src.coco_convert import yolo_to_coco_box, main as coco_main


def test_yolo_to_coco_box_basic():
    # center (0.5, 0.5), 0.2 x 0.2 in a 100x100 image -> top-left (40,40), 20x20
    out = yolo_to_coco_box(0.5, 0.5, 0.2, 0.2, 100, 100)
    assert out == [40.0, 40.0, 20.0, 20.0]


def test_yolo_to_coco_corner_box():
    # tiny box at corner
    x = 0.05
    y = 0.05
    w = 0.1
    h = 0.1
    out = yolo_to_coco_box(x, y, w, h, 200, 200)
    # top-left = (cx-w/2, cy-h/2)*W = (0.0, 0.0)
    assert pytest.approx(out[0], abs=1e-6) == 0.0
    assert pytest.approx(out[1], abs=1e-6) == 0.0
    assert pytest.approx(out[2], abs=1e-6) == 20.0


def test_full_pipeline(tmp_path):
    img_dir = tmp_path / "imgs"
    lbl_dir = tmp_path / "lbls"
    img_dir.mkdir()
    lbl_dir.mkdir()

    arr = np.zeros((50, 50, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_dir / "a.jpg")
    (lbl_dir / "a.txt").write_text("0 0.5 0.5 0.4 0.4\n2 0.2 0.2 0.1 0.1\n")

    names_yaml = tmp_path / "data.yaml"
    names_yaml.write_text(yaml.safe_dump({"names": {0: "helmet", 1: "no_helmet", 2: "vest", 3: "no_vest", 4: "person"}}))

    out = tmp_path / "out.json"

    args = SimpleNamespace(
        images=str(img_dir),
        labels=str(lbl_dir),
        names=str(names_yaml),
        out=str(out),
    )

    coco_main(args)

    data = json.loads(out.read_text())
    assert len(data["images"]) == 1
    assert len(data["annotations"]) == 2
    cats = {c["id"]: c["name"] for c in data["categories"]}
    assert cats[0] == "helmet"
    assert cats[2] == "vest"
