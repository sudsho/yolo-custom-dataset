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

## Quickstart

```bash
# 1. install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. fetch + split data
python src/data_prep.py --src data/raw --dst data --val-frac 0.15 --test-frac 0.10

# 3. train
python src/train.py --data configs/data.yaml --hyp configs/hyp.yaml --img 640 --epochs 50 --batch 16 --weights yolov5s.pt

# 4. evaluate
python src/evaluate.py --weights runs/train/exp/weights/best.pt --data configs/data.yaml

# 5. demo
streamlit run streamlit_app.py
```

WIP. results below once training is in.
