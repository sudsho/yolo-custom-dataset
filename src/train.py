"""Wrapper around yolov5/train.py.

We don't reimplement training; we shell out to ultralytics yolov5 which is
expected to be cloned next to this repo (or pip-installed via
`pip install git+https://github.com/ultralytics/yolov5@v6.1`).
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main(args):
    yolov5_dir = Path(args.yolov5_dir).resolve()
    train_py = yolov5_dir / "train.py"
    if not train_py.exists():
        sys.exit(f"yolov5/train.py not found at {train_py}")

    cmd = [
        sys.executable, str(train_py),
        "--data", args.data,
        "--hyp", args.hyp,
        "--img", str(args.img),
        "--epochs", str(args.epochs),
        "--batch", str(args.batch),
        "--weights", args.weights,
        "--name", args.name,
    ]
    if args.workers is not None:
        cmd += ["--workers", str(args.workers)]
    if args.device:
        cmd += ["--device", args.device]
    if args.cache:
        cmd += ["--cache", args.cache]
    if args.patience is not None:
        cmd += ["--patience", str(args.patience)]
    if args.evolve is not None:
        cmd += ["--evolve", str(args.evolve)]
    if args.resume:
        cmd += ["--resume"]
    if args.project:
        cmd += ["--project", args.project]
    print("running:", " ".join(cmd))
    subprocess.check_call(cmd)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--yolov5-dir", default="yolov5")
    p.add_argument("--data", default="configs/data.yaml")
    p.add_argument("--hyp", default="configs/hyp.yaml")
    p.add_argument("--img", type=int, default=640)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--weights", default="yolov5s.pt")
    p.add_argument("--name", default="ppe-exp")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--device", default=None, help="cuda device, e.g. 0 or 0,1,2,3 or cpu")
    p.add_argument("--cache", default=None, choices=[None, "ram", "disk"])
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--evolve", type=int, default=None, help="number of generations of yolov5 hyp evolution")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--project", default=None)
    main(p.parse_args())
