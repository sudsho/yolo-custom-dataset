"""Convert YOLOv5 normalised txt labels to COCO json (needed for some
dashboards / FiftyOne / pycocotools eval).

Usage:
    python src/coco_convert.py --images data/images/val --labels data/labels/val \
        --names configs/data.yaml --out data/val_coco.json
"""
import argparse
import json
from pathlib import Path

from PIL import Image
import yaml


def yolo_to_coco_box(x, y, w, h, W, H):
    # yolov5 stores cx, cy, w, h normalised to image dims
    cx = x * W
    cy = y * H
    bw = w * W
    bh = h * H
    return [cx - bw / 2, cy - bh / 2, bw, bh]


def main(args):
    with open(args.names) as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, dict):
        cats = [{"id": int(k), "name": v} for k, v in sorted(names.items())]
    else:
        cats = [{"id": i, "name": n} for i, n in enumerate(names)]

    images = []
    annotations = []
    ann_id = 1
    img_dir = Path(args.images)
    lbl_dir = Path(args.labels)

    for img_id, img_path in enumerate(sorted(img_dir.iterdir()), start=1):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        with Image.open(img_path) as im:
            W, H = im.size
        images.append({
            "id": img_id,
            "file_name": img_path.name,
            "width": W,
            "height": H,
        })
        lbl = lbl_dir / (img_path.stem + ".txt")
        if not lbl.exists():
            continue
        with open(lbl) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
                bbox = yolo_to_coco_box(x, y, w, h, W, H)
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                })
                ann_id += 1

    coco = {"images": images, "annotations": annotations, "categories": cats}
    with open(args.out, "w") as f:
        json.dump(coco, f)
    print(f"wrote {args.out} | {len(images)} images, {len(annotations)} boxes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--names", default="configs/data.yaml")
    p.add_argument("--out", required=True)
    main(p.parse_args())
