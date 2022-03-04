# data

This directory is mostly gitignored. After running `src/data_prep.py` it
should look like:

```
data/
  raw/                 (the unzipped roboflow export)
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

To pull the dataset:

1. Sign in to Roboflow Public Datasets, get the YOLOv5 PyTorch export of the
   Hard Hat Workers set.
2. Drop the zip into `data/raw/` and unzip.
3. Run `python src/data_prep.py`.
