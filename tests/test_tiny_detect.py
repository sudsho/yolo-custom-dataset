"""tests for src.tiny_detect (offline CPU detection primitives)."""
import numpy as np
import torch

from src.tiny_detect import letterbox, box_iou, nms, TinyDetector, decode_predictions


def test_letterbox_square_and_ratio():
    img = np.full((40, 80, 3), 200, dtype=np.uint8)  # wide
    out, r, (pw, ph) = letterbox(img, new_shape=64, color=114)
    assert out.shape == (64, 64, 3)
    assert abs(r - 0.8) < 1e-6
    # wide image pads vertically only
    assert pw == 0 and ph > 0
    # padded region is the fill color
    assert (out[0] == 114).all()


def test_letterbox_tall_image_pads_horizontally():
    img = np.full((80, 40, 3), 50, dtype=np.uint8)  # tall
    out, r, (pw, ph) = letterbox(img, new_shape=64)
    assert out.shape == (64, 64, 3)
    assert ph == 0 and pw > 0


def test_box_iou_identical_and_disjoint():
    a = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    b = torch.tensor([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=torch.float32)
    iou = box_iou(a, b)
    assert iou.shape == (1, 2)
    assert abs(iou[0, 0].item() - 1.0) < 1e-6
    assert iou[0, 1].item() < 1e-6


def test_box_iou_half_overlap():
    a = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    b = torch.tensor([[5, 0, 15, 10]], dtype=torch.float32)
    # intersection 50, union 150 -> 1/3
    assert abs(box_iou(a, b)[0, 0].item() - (1.0 / 3.0)) < 1e-6


def test_nms_suppresses_overlap():
    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8, 0.7])
    keep = nms(boxes, scores, iou_thres=0.45)
    assert keep.tolist() == [0, 2]


def test_nms_empty():
    keep = nms(torch.empty((0, 4)), torch.empty((0,)))
    assert keep.numel() == 0


def test_tiny_detector_output_shape():
    torch.manual_seed(0)
    nc, na, bs = 5, 3, 2
    model = TinyDetector(nc=nc, anchors=na, width=16).eval()
    x = torch.rand(bs, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (bs, na, 8, 8, 5 + nc)
    assert torch.isfinite(out).all()


def test_tiny_detector_grid_scales_with_input():
    model = TinyDetector(nc=5, anchors=3, width=8).eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 128, 128))
    # stride 8 -> 16x16 grid
    assert out.shape == (1, 3, 16, 16, 10)


def test_decode_predictions_structure():
    torch.manual_seed(1)
    model = TinyDetector(nc=5, anchors=3, width=16).eval()
    with torch.no_grad():
        pred = model(torch.rand(1, 3, 64, 64))
    boxes, scores, classes = decode_predictions(pred, stride=8, conf_thres=0.05)
    assert boxes.ndim == 2 and boxes.shape[1] == 4
    assert boxes.shape[0] == scores.shape[0] == classes.shape[0]
    if classes.numel() > 0:
        assert int(classes.max()) < 5
