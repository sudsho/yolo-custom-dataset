# CPU image by default. For GPU: change FROM to nvidia/cuda:11.3.1-runtime-ubuntu20.04
# and `pip install torch==1.11.0+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html`
FROM python:3.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ffmpeg \
        libsm6 \
        libxext6 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# yolov5 v6.1 in /opt so it's not in the bind mount during dev
RUN git clone --branch v6.1 --depth 1 https://github.com/ultralytics/yolov5.git /opt/yolov5 \
    && pip install -r /opt/yolov5/requirements.txt

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY . .

ENV PPE_YOLOV5_DIR=/opt/yolov5

EXPOSE 8000 8501

# default: run the api. compose overrides for the streamlit container.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
