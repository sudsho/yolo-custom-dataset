"""Tiny-CPU offline smoke for yolo-custom-dataset.

Runs with NO GPU, NO network, NO pretrained-weight download, and NO ultralytics
install required. It exercises the offline building blocks of the detection
pipeline and asserts their output structure:

  1. dataset config parsing        (src.utils.load_yaml on configs/data.yaml)
  2. YOLO<->COCO box conversion     (src.coco_convert.yolo_to_coco_box)
  3. dataset split + class stats    (src.data_prep on synthetic images/labels)
  4. letterbox resize               (src.tiny_detect.letterbox)
  5. tiny from-scratch detector     (src.tiny_detect.TinyDetector forward pass)
  6. IoU + NMS + decode             (src.tiny_detect.box_iou / nms / decode)
  7. ultralytics YOLO forward       (only if importable; skipped otherwise, and
                                     even then built with random weights, no
                                     download)

The real mAP headline needs ultralytics/yolov5 + coco-pretrained weights + the
Roboflow PPE dataset + a GPU. That path is NOT run here on purpose.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_yaml, draw_boxes  # noqa: E402
from src.coco_convert import yolo_to_coco_box  # noqa: E402
from src.data_prep import list_images, stratify_classes, class_counts, main as split_main  # noqa: E402
from src.tiny_detect import (  # noqa: E402
    letterbox, box_iou, nms, TinyDetector, decode_predictions,
)

try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None


def _rule(title):
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)


def step_config():
    _rule("1. dataset config parsing (configs/data.yaml)")
    cfg = load_yaml(str(ROOT / "configs" / "data.yaml"))
    names = cfg["names"]
    nc = cfg["nc"]
    assert nc == len(names) == 5, "expected 5 PPE classes"
    print(f"nc={nc}  names={names}")
    print(f"train={cfg['train']}  val={cfg['val']}  test={cfg['test']}")
    return cfg


def step_box_convert():
    _rule("2. YOLO -> COCO box conversion")
    # center (0.5,0.5), 0.2x0.2 box in a 100x100 image -> top-left (40,40) 20x20
    box = yolo_to_coco_box(0.5, 0.5, 0.2, 0.2, 100, 100)
    assert box == [40.0, 40.0, 20.0, 20.0], box
    print(f"yolo(0.5,0.5,0.2,0.2) @100x100 -> coco xywh {box}  OK")


def _make_synth_dataset(root, n=8, size=48):
    """Write n tiny synthetic jpgs + yolov5 label txts under root/raw."""
    from PIL import Image
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        Image.fromarray(arr).save(raw / f"img_{i:02d}.jpg")
        # 1-2 boxes per image, class ids 0..4
        lines = []
        for _ in range(rng.integers(1, 3)):
            c = int(rng.integers(0, 5))
            cx, cy = rng.uniform(0.3, 0.7, 2)
            w, h = rng.uniform(0.1, 0.3, 2)
            lines.append(f"{c} {cx:.4f} {cy:.4f} {w:.4f} {h:.4f}")
        (raw / f"img_{i:02d}.txt").write_text("\n".join(lines) + "\n")
    return raw


def step_data_prep(tmp):
    _rule("3. dataset split + class-balance stats (synthetic)")
    root = Path(tmp) / "ds"
    raw = _make_synth_dataset(root, n=8)
    imgs = list_images(raw)
    assert len(imgs) == 8, len(imgs)

    # stratify + class_counts on one label file
    sample = sorted(raw.glob("*.txt"))[0]
    classes = stratify_classes(sample)
    counts = class_counts(sample, n_classes=5)
    assert sum(counts) == len(classes)
    print(f"found {len(imgs)} synthetic images; first label classes={classes} counts={counts}")

    from types import SimpleNamespace
    args = SimpleNamespace(src=str(raw), dst=str(root / "out"),
                           val_frac=0.25, test_frac=0.25, seed=42)
    split_main(args)
    train_imgs = list((root / "out" / "images" / "train").glob("*.jpg"))
    assert len(train_imgs) > 0, "split produced no train images"
    print(f"split ok -> {len(train_imgs)} train images written to disk")


def step_letterbox():
    _rule("4. letterbox resize (aspect-preserving pad to 64x64)")
    img = np.full((40, 80, 3), 200, dtype=np.uint8)  # wide image
    out, r, (pw, ph) = letterbox(img, new_shape=64, color=114)
    assert out.shape == (64, 64, 3), out.shape
    # wide image: padding goes top/bottom, ratio = 64/80 = 0.8
    assert abs(r - 0.8) < 1e-6, r
    assert pw == 0 and ph > 0, (pw, ph)
    print(f"input (40,80,3) -> {out.shape}  ratio={r:.3f}  pad(w,h)=({pw},{ph})  OK")


def step_tiny_forward():
    _rule("5. tiny from-scratch detector forward pass (random weights)")
    torch.manual_seed(0)
    nc, na, bs = 5, 3, 2
    model = TinyDetector(nc=nc, anchors=na, width=16).eval()
    n_params = sum(p.numel() for p in model.parameters())
    x = torch.rand(bs, 3, 64, 64)  # 64/8 = 8x8 grid
    with torch.no_grad():
        out = model(x)
    exp = (bs, na, 8, 8, 5 + nc)
    assert out.shape == exp, f"{out.shape} != {exp}"
    assert torch.isfinite(out).all()
    print(f"params={n_params:,}  input={tuple(x.shape)} -> output={tuple(out.shape)}")
    print(f"canonical layout [B, anchors, gy, gx, 5+nc] = {exp}  OK")
    return model


def step_iou_nms(model):
    _rule("6. IoU + NMS + decode")
    # IoU sanity: identical boxes -> 1.0, disjoint -> 0.0
    a = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    b = torch.tensor([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=torch.float32)
    iou = box_iou(a, b)
    assert abs(iou[0, 0] - 1.0) < 1e-6 and iou[0, 1] < 1e-6, iou
    print(f"box_iou identical={iou[0,0]:.3f} disjoint={iou[0,1]:.3f}  OK")

    # NMS collapses two heavily-overlapping boxes to one
    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8, 0.7])
    keep = nms(boxes, scores, iou_thres=0.45)
    assert keep.tolist() == [0, 2], keep.tolist()
    print(f"nms 3 boxes (two overlap) -> kept indices {keep.tolist()}  OK")

    # decode a real forward pass at a low threshold so we get candidates, then NMS
    torch.manual_seed(1)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        pred = model(x)
    dboxes, dscores, dcls = decode_predictions(pred, stride=8, conf_thres=0.05)
    if dboxes.shape[0] > 0:
        k = nms(dboxes, dscores, iou_thres=0.45)
        print(f"decode -> {dboxes.shape[0]} candidates, {len(k)} after NMS; "
              f"classes in {sorted(set(dcls.tolist()))}")
    else:
        print("decode -> 0 candidates above threshold (random weights); structure OK")


def step_draw():
    _rule("7. draw_boxes offline fallback (no cv2 needed)")
    if pd is None:
        print("pandas unavailable; skipped")
        return
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    df = pd.DataFrame([
        {"xmin": 5, "ymin": 5, "xmax": 30, "ymax": 30, "confidence": 0.9, "class": 0, "name": "helmet"},
    ])
    out = draw_boxes(img, df, {0: "helmet"})
    assert out.shape == img.shape and (out != img).any()
    print("draw_boxes rendered 1 box without cv2  OK")


def step_ultralytics():
    _rule("8. ultralytics YOLO forward (guarded; skips if not installed)")
    try:
        from ultralytics import YOLO  # noqa: F401
    except Exception as e:
        print(f"ultralytics not importable -> SKIP (expected offline). [{type(e).__name__}]")
        print("full training/inference headline needs ultralytics + pretrained weights + GPU")
        return
    # Build from a config (architecture only) with RANDOM weights. Never load a
    # pretrained .pt here -- that would trigger a download.
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.yaml")  # yaml = arch only, no weight download
        x = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            y = model.model(x)
        print(f"ultralytics YOLOv8n (random weights) forward ok; type={type(y).__name__}")
    except Exception as e:
        print(f"ultralytics present but forward skipped: {type(e).__name__}: {e}")


def main():
    print("yolo-custom-dataset :: tiny-CPU offline smoke")
    print(f"torch {torch.__version__}  device=cpu")
    step_config()
    step_box_convert()
    with tempfile.TemporaryDirectory() as tmp:
        step_data_prep(tmp)
    step_letterbox()
    model = step_tiny_forward()
    step_iou_nms(model)
    step_draw()
    step_ultralytics()
    _rule("SMOKE PASSED")
    print("all offline detection building blocks ran on CPU. No GPU, no downloads.")


if __name__ == "__main__":
    main()
