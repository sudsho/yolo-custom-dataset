"""tests for src.data_prep."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.data_prep import list_images, stratify_classes, class_counts, main


def make_image(p, size=(64, 64)):
    arr = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(p)


def test_list_images_extensions(tmp_path):
    make_image(tmp_path / "a.jpg")
    make_image(tmp_path / "b.png")
    (tmp_path / "c.txt").write_text("not an image")
    found = list_images(tmp_path)
    assert len(found) == 2


def test_stratify_empty_label(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("")
    assert stratify_classes(p) == []


def test_stratify_classes_parses_int(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("0 0.5 0.5 0.1 0.1\n4 0.2 0.2 0.05 0.05\n0 0.7 0.7 0.1 0.1\n")
    cls = stratify_classes(p)
    assert cls == [0, 4, 0]


def test_class_counts_drops_out_of_range(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("0 0 0 0 0\n7 0 0 0 0\n")  # 7 is out of range for nc=5
    counts = class_counts(p, n_classes=5)
    assert counts == [1, 0, 0, 0, 0]


def test_split_no_label_image_doesnt_crash(tmp_path):
    src = tmp_path / "raw"
    dst = tmp_path / "out"
    src.mkdir()
    make_image(src / "lonely.jpg")

    args = SimpleNamespace(
        src=str(src),
        dst=str(dst),
        val_frac=0.0,
        test_frac=0.0,
        seed=0,
    )

    main(args)
    assert (dst / "images" / "train" / "lonely.jpg").exists()
    # no label was provided, so labels/train should be empty
    assert not list((dst / "labels" / "train").glob("*.txt"))
