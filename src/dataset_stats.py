"""Walk labels/<split>/*.txt and print per-class counts + bbox-size stats.

Useful for spotting class imbalance and deciding on augmentation.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import yaml


def main(args):
    with open(args.names) as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, dict):
        id_to_name = {int(k): v for k, v in names.items()}
    else:
        id_to_name = {i: n for i, n in enumerate(names)}

    counts = Counter()
    widths = []
    heights = []
    n_imgs = 0
    n_empty = 0

    for lbl in Path(args.labels).glob("*.txt"):
        n_imgs += 1
        any_box = False
        with open(lbl) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                w = float(parts[3])
                h = float(parts[4])
                counts[cls] += 1
                widths.append(w)
                heights.append(h)
                any_box = True
        if not any_box:
            n_empty += 1

    print(f"images: {n_imgs} (empty: {n_empty})")
    total = sum(counts.values())
    print(f"boxes: {total}")
    print("\nclass counts:")
    for cls, c in sorted(counts.items()):
        print(f"  {cls:>2} {id_to_name.get(cls, '?'):<12} {c:>6}  ({c / total:.2%})")
    if widths:
        print(f"\nnorm width  mean={np.mean(widths):.3f} median={np.median(widths):.3f} std={np.std(widths):.3f}")
        print(f"norm height mean={np.mean(heights):.3f} median={np.median(heights):.3f} std={np.std(heights):.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", required=True)
    p.add_argument("--names", default="configs/data.yaml")
    main(p.parse_args())
