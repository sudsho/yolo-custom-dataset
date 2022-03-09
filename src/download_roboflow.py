"""Pull the dataset from Roboflow into data/raw.

You need the API key from your roboflow account settings; export it first:

    export ROBOFLOW_API_KEY=...

Defaults pull the public Hard Hat Workers dataset's YOLOv5 PyTorch export.
"""
import argparse
import os
import sys
from pathlib import Path


def main(args):
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit("ROBOFLOW_API_KEY not set")

    try:
        from roboflow import Roboflow
    except ImportError:
        sys.exit("pip install roboflow")

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(args.workspace).project(args.project)
    dataset = project.version(args.version).download("yolov5pytorch", location=args.dst)
    print(f"downloaded to: {dataset.location}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", default="joseph-nelson")
    p.add_argument("--project", default="hard-hat-workers")
    p.add_argument("--version", type=int, default=2)
    p.add_argument("--dst", default="data/raw")
    main(p.parse_args())
