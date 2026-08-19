"""Tiny from-scratch detection primitives for the CPU smoke test.

None of this touches ultralytics or downloads weights. It exists so the repo has
an offline, no-GPU path that exercises the object-detection building blocks the
full YOLOv5 pipeline relies on: letterbox resize, IoU, NMS, and a single-scale
YOLO-style grid head forward pass. The real training / inference path
(src/train.py, src/predict.py) still uses ultralytics/yolov5 and pretrained
weights; see the README for what the smoke does and does not cover.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def letterbox(img, new_shape=640, color=114):
    """Resize a HxWx3 uint8 image to a square new_shape keeping aspect ratio,
    padding the short side (same idea as yolov5's letterbox).

    Returns (padded_img, ratio, (pad_w, pad_h)).
    """
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))  # (w, h)

    # nearest-neighbour resize with numpy so we do not need cv2 / PIL here.
    xs = (np.arange(new_unpad[0]) / r).astype(np.int64).clip(0, w - 1)
    ys = (np.arange(new_unpad[1]) / r).astype(np.int64).clip(0, h - 1)
    resized = img[ys][:, xs]

    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2

    out = np.full((new_shape[0], new_shape[1], img.shape[2]), color, dtype=img.dtype)
    out[top:top + new_unpad[1], left:left + new_unpad[0]] = resized
    return out, r, (left, top)


def box_iou(boxes1, boxes2):
    """Pairwise IoU. boxes in xyxy. boxes1:[N,4], boxes2:[M,4] -> [N,M]."""
    boxes1 = torch.as_tensor(boxes1, dtype=torch.float32)
    boxes2 = torch.as_tensor(boxes2, dtype=torch.float32)
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-9)


def nms(boxes, scores, iou_thres=0.45):
    """Greedy non-max suppression. boxes xyxy [N,4], scores [N] -> kept indices."""
    boxes = torch.as_tensor(boxes, dtype=torch.float32)
    scores = torch.as_tensor(scores, dtype=torch.float32)
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thres]
    return torch.tensor(keep, dtype=torch.long)


class TinyDetector(nn.Module):
    """A minimal single-scale YOLO-style detector head.

    Backbone: three stride-2 conv blocks (total stride 8), so a 64x64 input maps
    to an 8x8 grid. Head predicts, per anchor and grid cell:
    [tx, ty, tw, th, obj, *classes]. Output is reshaped to the canonical yolov5
    layout [B, anchors, gy, gx, 5+nc] so tests can assert the structure.
    """

    def __init__(self, nc=5, anchors=3, width=16):
        super().__init__()
        self.nc = nc
        self.na = anchors
        self.no = 5 + nc  # xywh + obj + classes

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=2, padding=1),
                nn.BatchNorm2d(cout),
                nn.SiLU(inplace=True),
            )

        self.backbone = nn.Sequential(
            block(3, width),
            block(width, width * 2),
            block(width * 2, width * 4),
        )
        self.head = nn.Conv2d(width * 4, self.na * self.no, 1)

    def forward(self, x):
        feat = self.backbone(x)
        b, _, gy, gx = feat.shape
        out = self.head(feat)
        # [B, na*no, gy, gx] -> [B, na, gy, gx, no]
        out = out.view(b, self.na, self.no, gy, gx).permute(0, 1, 3, 4, 2).contiguous()
        return out


def decode_predictions(pred, stride, conf_thres=0.25):
    """Turn a raw TinyDetector grid into candidate xyxy boxes + scores + classes.

    This is a compact stand-in for yolov5's detect-layer decode: sigmoid the
    box/obj/class channels, place each cell on the image grid, and threshold on
    obj * class_conf. Returns (boxes_xyxy, scores, classes) tensors.
    """
    b, na, gy, gx, no = pred.shape
    assert b == 1, "decode helper handles one image at a time"
    p = pred.sigmoid()

    yv, xv = torch.meshgrid(torch.arange(gy), torch.arange(gx), indexing="ij")
    grid = torch.stack((xv, yv), dim=-1).float()  # [gy,gx,2]

    boxes, scores, classes = [], [], []
    for a in range(na):
        pa = p[0, a]  # [gy,gx,no]
        cxy = (pa[..., 0:2] * 2 - 0.5 + grid) * stride
        wh = (pa[..., 2:4] * 2) ** 2 * stride
        obj = pa[..., 4]
        cls_conf, cls_idx = pa[..., 5:].max(dim=-1)
        conf = obj * cls_conf

        x1 = cxy[..., 0] - wh[..., 0] / 2
        y1 = cxy[..., 1] - wh[..., 1] / 2
        x2 = cxy[..., 0] + wh[..., 0] / 2
        y2 = cxy[..., 1] + wh[..., 1] / 2
        xyxy = torch.stack((x1, y1, x2, y2), dim=-1).reshape(-1, 4)

        m = conf.reshape(-1) > conf_thres
        boxes.append(xyxy[m])
        scores.append(conf.reshape(-1)[m])
        classes.append(cls_idx.reshape(-1)[m])

    if boxes:
        return torch.cat(boxes), torch.cat(scores), torch.cat(classes)
    return torch.empty((0, 4)), torch.empty((0,)), torch.empty((0,), dtype=torch.long)
