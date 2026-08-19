"""Run a trained yolov5 model on an image.

Loads the model via torch.hub from the local yolov5 clone (faster than
shelling out for one-off inference).
"""
import argparse
from pathlib import Path

import torch


def _save_bgr(path, rgb_img):
    """write an RGB numpy image to disk. Uses cv2 if present, else Pillow so the
    module imports fine in a headless / offline env without opencv installed."""
    try:
        import cv2
        cv2.imwrite(str(path), rgb_img[..., ::-1])
    except ModuleNotFoundError:
        from PIL import Image
        Image.fromarray(rgb_img).save(str(path))


def load_model(weights, yolov5_dir="yolov5"):
    model = torch.hub.load(yolov5_dir, "custom", path=weights, source="local")
    return model


def predict(model, image_path, conf=0.25, iou=0.45):
    model.conf = conf
    model.iou = iou
    results = model(image_path)
    df = results.pandas().xyxy[0]
    return df, results


def predict_dir(model, dir_path, conf, iou, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for img in sorted(Path(dir_path).iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        df, results = predict(model, str(img), conf, iou)
        results.render()
        _save_bgr(out_dir / img.name, results.ims[0])
        for _, r in df.iterrows():
            rows.append((img.name, int(r["class"]), str(r["name"]), float(r["confidence"])))
    return rows


def main(args):
    model = load_model(args.weights, args.yolov5_dir)
    if args.dir:
        rows = predict_dir(model, args.dir, args.conf, args.iou, args.save or "runs/predict_dir")
        print(f"detected {len(rows)} boxes across {len(set(r[0] for r in rows))} images")
        return

    df, results = predict(model, args.image, conf=args.conf, iou=args.iou)
    print(df)
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        results.render()
        _save_bgr(out, results.ims[0])
        print(f"saved annotated image -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--image", default=None)
    p.add_argument("--dir", default=None, help="run on every image in this dir")
    p.add_argument("--yolov5-dir", default="yolov5")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--save", default=None)
    main(p.parse_args())
