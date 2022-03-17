"""Recompute anchors for the dataset using k-means.

YOLOv5 already does autoanchor at training start, but it can fail on small
datasets and silently keep COCO anchors. This script lets me sanity-check.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans


def gather_wh(labels_dir):
    wh = []
    for lbl in Path(labels_dir).glob("*.txt"):
        with open(lbl) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                wh.append((float(parts[3]), float(parts[4])))
    return np.array(wh)


def main(args):
    wh = gather_wh(args.labels)
    print(f"got {len(wh)} boxes")
    km = KMeans(n_clusters=args.k, n_init=10, random_state=0).fit(wh)
    centers = km.cluster_centers_
    centers = centers[centers[:, 0].argsort()]
    # scale to image size for readability
    print("anchors (w,h) at img=640:")
    for w, h in centers * 640:
        print(f"  {w:.1f}, {h:.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", required=True)
    p.add_argument("--k", type=int, default=9)
    main(p.parse_args())
