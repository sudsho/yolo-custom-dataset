# yolo-custom-dataset

YOLOv5 fine-tuned on a custom PPE detection dataset (helmets, vests, persons).

Goal: train a small YOLOv5 model on a Roboflow PPE dataset, wrap it in a Streamlit demo, and ship it to AWS EC2.

![arch](docs/img/arch.png)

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

## Results

Best run (yolov5s, 100 epochs, mosaic + mixup 0.1, lr0=0.0032):

| metric           | value |
|------------------|-------|
| mAP@0.5          | 0.78  |
| mAP@0.5:0.95     | 0.49  |
| inference latency (T4, 640) | 12 ms |

Per-class breakdown and run-by-run notes live in `docs/results.md` and the
training tips are in `docs/training-notes.md`.

## Demo

The Streamlit app lets you upload a site photo and tweak the confidence /
NMS-IoU sliders. Boxes are drawn directly on the image and a per-class count
bar chart is shown.

![streamlit screenshot](docs/img/streamlit-demo.png)

## Serving

Two ways to serve:
- `streamlit_app.py` for humans
- `src/api/main.py` for machines (`POST /detect`, `POST /detect_image`)

The FastAPI service returns:
```json
{
  "n": 2,
  "boxes": [
    {"xmin": 124.5, "ymin": 88.0, "xmax": 178.2, "ymax": 142.7,
     "confidence": 0.91, "cls": 0, "name": "helmet"},
    {"xmin": 240.1, "ymin": 220.4, "xmax": 305.6, "ymax": 320.9,
     "confidence": 0.84, "cls": 4, "name": "person"}
  ]
}
```

## Deploy (AWS EC2)

End-state for a single-node deploy:

```
client -> ALB :443 -> EC2 (g4dn.xlarge) -> nginx -> gunicorn -> fastapi
                                                  -> streamlit :8501
```

Steps:

1. `cd terraform && terraform init && terraform apply` (with your VPC/subnet/keypair vars)
2. The EC2 user_data installs Docker + nvidia-container-toolkit if a GPU is present.
3. `scp docker-compose.yml ubuntu@<host>:/opt/ppe/` and start: `sudo systemctl start ppe`.
4. Front the instance with an ALB (terraform target group + listener; example in `terraform/notes.md`).
5. nginx terminates TLS and reverse-proxies `/` to streamlit and `/api/` to fastapi.

See `docs/deploy.md` for the nginx + gunicorn config.

## Tests

```bash
pip install -r requirements.txt
pytest -q
```

The api tests mock out the yolov5 model so you can run them without weights.

## Reproducibility

- random seed pinned in `data_prep.py` (default 42)
- yolov5 v6.1 (pinned in Dockerfile + Makefile)
- pytorch 1.11 + cuda 11.3 (build matrix in `requirements.txt`)
- mlflow tracks every run; results.csv copied into mlflow via `src/track.py`

## License

MIT, see [LICENSE](LICENSE).
