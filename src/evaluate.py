"""Run yolov5 val.py on a trained checkpoint to get mAP."""
import argparse
import subprocess
import sys
from pathlib import Path


def main(args):
    yolov5_dir = Path(args.yolov5_dir).resolve()
    val_py = yolov5_dir / "val.py"
    if not val_py.exists():
        sys.exit(f"yolov5/val.py not found at {val_py}")

    cmd = [
        sys.executable, str(val_py),
        "--weights", args.weights,
        "--data", args.data,
        "--img", str(args.img),
        "--task", args.task,
    ]
    if args.save_txt:
        cmd.append("--save-txt")
    if args.save_json:
        cmd.append("--save-json")
    print("running:", " ".join(cmd))
    subprocess.check_call(cmd)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default="configs/data.yaml")
    p.add_argument("--yolov5-dir", default="yolov5")
    p.add_argument("--img", type=int, default=640)
    p.add_argument("--task", default="val", choices=["val", "test", "study"])
    p.add_argument("--save-txt", action="store_true")
    p.add_argument("--save-json", action="store_true")
    main(p.parse_args())
