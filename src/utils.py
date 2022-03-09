"""small helpers shared by data_prep / train / predict."""
import os
import yaml
from pathlib import Path


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def project_root():
    # src/utils.py -> src -> repo root
    return Path(__file__).resolve().parent.parent


def ensure_dir(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


# fixed BGR colors for the 5 ppe classes (so the demo doesn't randomize each load)
CLASS_COLORS = {
    0: (0, 200, 0),       # helmet -> green
    1: (0, 0, 220),       # no_helmet -> red
    2: (0, 180, 220),     # vest -> yellow
    3: (40, 40, 200),     # no_vest -> dark red
    4: (220, 140, 0),     # person -> blue
}


def draw_boxes(img, df, names):
    """img: HxWx3 BGR numpy; df: yolov5 pandas xyxy with cols xmin,ymin,xmax,ymax,confidence,class,name."""
    import cv2
    out = img.copy()
    for _, row in df.iterrows():
        x1, y1, x2, y2 = map(int, [row["xmin"], row["ymin"], row["xmax"], row["ymax"]])
        cls = int(row["class"])
        color = CLASS_COLORS.get(cls, (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{names.get(cls, cls)} {row['confidence']:.2f}"
        cv2.putText(out, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out
