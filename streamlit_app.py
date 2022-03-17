"""Streamlit demo: upload an image, see PPE detections."""
import io

import numpy as np
import streamlit as st
from PIL import Image

from src.predict import load_model, predict


st.set_page_config(page_title="PPE Detection", layout="wide")
st.title("PPE Detection (YOLOv5)")
st.write("upload a site photo, get helmets / vests / no-helmets boxed.")


@st.cache(allow_output_mutation=True)
def get_model(weights, yolov5_dir):
    return load_model(weights, yolov5_dir)


CLASS_NAMES = ["helmet", "no_helmet", "vest", "no_vest", "person"]

with st.sidebar:
    weights = st.text_input("weights", "runs/train/ppe-exp/weights/best.pt")
    yolov5_dir = st.text_input("yolov5 dir", "yolov5")
    conf = st.slider("confidence", 0.0, 1.0, 0.25, 0.01)
    iou = st.slider("nms iou", 0.0, 1.0, 0.45, 0.01)
    show_classes = st.multiselect("show classes", CLASS_NAMES, default=CLASS_NAMES)


upload = st.file_uploader("image", type=["jpg", "jpeg", "png"])
if upload is None:
    st.info("waiting for upload")
    st.stop()

img = Image.open(io.BytesIO(upload.read())).convert("RGB")
st.image(img, caption="input", use_column_width=True)

with st.spinner("running yolov5..."):
    model = get_model(weights, yolov5_dir)
    df, results = predict(model, np.array(img), conf=conf, iou=iou)

# filter to whatever classes the user wants to see
if show_classes:
    df = df[df["name"].isin(show_classes)]

results.render()
st.image(results.ims[0], caption=f"detections ({len(df)} boxes)", use_column_width=True)
st.dataframe(df)

# per-class summary
if not df.empty:
    st.subheader("per-class counts")
    st.bar_chart(df.groupby("name").size())
