.PHONY: help install yolov5 data train eval app api test smoke docker

help:
	@echo "make smoke     tiny-CPU offline smoke (no GPU / download / ultralytics)"
	@echo "make install   pip install requirements"
	@echo "make yolov5    clone ultralytics/yolov5 v6.1 next to repo"
	@echo "make data      pull from roboflow + split"
	@echo "make train     run training (assumes data prepared)"
	@echo "make eval      run val on test split"
	@echo "make app       streamlit demo"
	@echo "make api       fastapi service on :8000"
	@echo "make test      pytest"
	@echo "make docker    build docker image"

smoke:
	python scripts/smoke.py

install:
	pip install -r requirements.txt

yolov5:
	[ -d yolov5 ] || git clone --branch v6.1 https://github.com/ultralytics/yolov5.git yolov5
	pip install -r yolov5/requirements.txt

data:
	python src/download_roboflow.py
	python src/data_prep.py --src data/raw --dst data

train:
	python src/train.py --data configs/data.yaml --hyp configs/hyp.yaml --img 640 --epochs 50 --batch 16

eval:
	python src/evaluate.py --weights runs/train/ppe-exp/weights/best.pt --data configs/data.yaml --task test

app:
	streamlit run streamlit_app.py

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000

test:
	pytest -q

docker:
	docker build -t ppe-detection:latest .

export-onnx:
	python src/export_onnx.py --weights runs/train/ppe-exp/weights/best.pt --simplify

mlflow-ui:
	mlflow ui --port 5000
