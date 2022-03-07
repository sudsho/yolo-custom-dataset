"""Run a trained yolov5 model on an image.

Loads the model via torch.hub from the local yolov5 clone (faster than
shelling out for one-off inference).
"""
import argparse
from pathlib import Path

import cv2
import torch


def load_model(weights, yolov5_dir="yolov5"):
    model = torch.hub.load(yolov5_dir, "custom", path=weights, source="local")
    return model


def predict(model, image_path, conf=0.25, iou=0.45):
    model.conf = conf
    model.iou = iou
    results = model(image_path)
    df = results.pandas().xyxy[0]
    return df, results


def main(args):
    model = load_model(args.weights, args.yolov5_dir)
    df, results = predict(model, args.image, conf=args.conf, iou=args.iou)
    print(df)
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        results.render()
        # results.imgs[0] is BGR-ish numpy
        cv2.imwrite(str(out), results.ims[0][..., ::-1])
        print(f"saved annotated image -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--yolov5-dir", default="yolov5")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--save", default=None)
    main(p.parse_args())
