"""Split a flat YOLOv5-format dataset into train/val/test."""
import argparse
import random
import shutil
from pathlib import Path


IMG_EXTS = {".jpg", ".jpeg", ".png"}


def list_images(src):
    return [p for p in Path(src).rglob("*") if p.suffix.lower() in IMG_EXTS]


def stratify_classes(label_path):
    """count class ids in a yolov5 label file (one box per line: cls x y w h)."""
    if not label_path.exists():
        return []
    out = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                out.append(int(parts[0]))
    return out


def class_counts(label_path, n_classes):
    counts = [0] * n_classes
    for c in stratify_classes(label_path):
        if 0 <= c < n_classes:
            counts[c] += 1
    return counts


def main(args):
    random.seed(args.seed)
    src = Path(args.src)
    dst = Path(args.dst)

    imgs = list_images(src)
    random.shuffle(imgs)

    n = len(imgs)
    n_test = int(n * args.test_frac)
    n_val = int(n * args.val_frac)
    n_train = n - n_val - n_test

    splits = {
        "train": imgs[:n_train],
        "val": imgs[n_train:n_train + n_val],
        "test": imgs[n_train + n_val:],
    }
    print(f"total={n} train={n_train} val={n_val} test={n_test}")

    per_split_counts = {"train": [0]*5, "val": [0]*5, "test": [0]*5}

    for split, files in splits.items():
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in files:
            shutil.copy2(img, dst / "images" / split / img.name)
            # find the matching .txt label sitting next to the image (or in a
            # parallel labels/ folder). roboflow exports either layout.
            # roboflow exports either:
            #   <split>/images/foo.jpg + <split>/labels/foo.txt   (preferred)
            #   foo.jpg + foo.txt next to each other               (older)
            candidates = [
                img.with_suffix(".txt"),
                img.parent.parent / "labels" / (img.stem + ".txt"),
                img.parent / "labels" / (img.stem + ".txt"),
            ]
            label = next((c for c in candidates if c.exists()), None)
            if label is not None:
                shutil.copy2(label, dst / "labels" / split / (img.stem + ".txt"))
                for c in stratify_classes(label):
                    if 0 <= c < 5:
                        per_split_counts[split][c] += 1

    print("\nclass balance per split:")
    for split, counts in per_split_counts.items():
        print(f"  {split:>5}  {counts}")
            else:
                # no label = treated as background, fine for yolov5
                pass


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
