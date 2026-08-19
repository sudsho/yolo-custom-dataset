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
    """img: HxWx3 BGR numpy; df: yolov5 pandas xyxy with cols xmin,ymin,xmax,ymax,confidence,class,name.

    Uses cv2 when available. Falls back to a pure-numpy/Pillow drawer so the
    demo and tests run in a headless / offline env without opencv installed.
    """
    try:
        import cv2
    except ModuleNotFoundError:
        return _draw_boxes_pil(img, df, names)

    out = img.copy()
    for _, row in df.iterrows():
        x1, y1, x2, y2 = map(int, [row["xmin"], row["ymin"], row["xmax"], row["ymax"]])
        cls = int(row["class"])
        color = CLASS_COLORS.get(cls, (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{names.get(cls, cls)} {row['confidence']:.2f}"
        cv2.putText(out, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def _draw_boxes_pil(img, df, names):
    """cv2-free fallback. Keeps the same BGR-in / BGR-out contract as draw_boxes."""
    import numpy as np
    from PIL import Image, ImageDraw

    # img is BGR; PIL expects RGB, so flip channels in and back out.
    pil = Image.fromarray(img[..., ::-1].copy())
    drw = ImageDraw.Draw(pil)
    for _, row in df.iterrows():
        x1, y1, x2, y2 = map(int, [row["xmin"], row["ymin"], row["xmax"], row["ymax"]])
        cls = int(row["class"])
        b, g, r = CLASS_COLORS.get(cls, (200, 200, 200))
        rgb = (r, g, b)
        drw.rectangle([x1, y1, x2, y2], outline=rgb, width=2)
        label = f"{names.get(cls, cls)} {row['confidence']:.2f}"
        drw.text((x1, max(0, y1 - 10)), label, fill=rgb)
    return np.asarray(pil)[..., ::-1].copy()
