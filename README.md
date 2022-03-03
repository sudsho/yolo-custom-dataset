# yolo-custom-dataset

YOLOv5 fine-tuned on a custom PPE detection dataset (helmets, vests, persons).

Goal: train a small YOLOv5 model on a Roboflow PPE dataset, wrap it in a Streamlit demo, and ship it to AWS EC2.

## Why

Construction sites still rely on manual PPE checks. A camera + simple object detector can flag missing helmets/vests in near real-time. YOLOv5 is fast enough on a single GPU and small enough to deploy to a t3 or g4 EC2.

## Stack
- YOLOv5 v6.1 (ultralytics)
- PyTorch 1.11
- Streamlit for the demo
- FastAPI for the JSON endpoint
- Docker, EC2

## Dataset

Roboflow Hard Hat Workers public set, augmented with the construction PPE dataset.
~5k labeled images, 5 classes:

| id | class      |
|----|------------|
| 0  | helmet     |
| 1  | no_helmet  |
| 2  | vest       |
| 3  | no_vest    |
| 4  | person     |

The Roboflow page hands out the YOLOv5 PyTorch export directly, so labels are
already in normalised xywh form. `src/data_prep.py` does a clean train/val/test
split and writes the `data.yaml` paths.

## Repo layout

```
yolo-custom-dataset/
  configs/        data.yaml, hyp.yaml
  src/            data_prep.py, train.py, predict.py, evaluate.py, utils.py
  src/api/        FastAPI service (main.py)
  streamlit_app.py
  data/           images/, labels/  (gitignored, populated by data_prep)
  notebooks/      eda.ipynb
  terraform/      EC2 + ALB IaC
  tests/
  Dockerfile, docker-compose.yml
```

WIP.
