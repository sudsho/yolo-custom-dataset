"""Run yolov5 export.py to produce ONNX (and optionally TorchScript)."""
import argparse
import subprocess
import sys
from pathlib import Path


def main(args):
    yolov5_dir = Path(args.yolov5_dir).resolve()
    export_py = yolov5_dir / "export.py"
    if not export_py.exists():
        sys.exit(f"yolov5/export.py not found at {export_py}")

    formats = ["onnx"]
    if args.torchscript:
        formats.append("torchscript")

    cmd = [
        sys.executable, str(export_py),
        "--weights", args.weights,
        "--include", *formats,
        "--img", str(args.img),
        "--batch", str(args.batch),
    ]
    if args.dynamic:
        cmd.append("--dynamic")
    if args.simplify:
        cmd.append("--simplify")
    print("running:", " ".join(cmd))
    subprocess.check_call(cmd)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--yolov5-dir", default="yolov5")
    p.add_argument("--img", type=int, default=640)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--simplify", action="store_true")
    p.add_argument("--torchscript", action="store_true")
    main(p.parse_args())
