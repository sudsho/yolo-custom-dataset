"""Streamlit demo: upload an image, see PPE detections."""
import streamlit as st


st.set_page_config(page_title="PPE Detection", layout="wide")
st.title("PPE Detection (YOLOv5)")
st.write("upload a site photo, get helmets / vests / no-helmets boxed.")

upload = st.file_uploader("image", type=["jpg", "jpeg", "png"])
if upload is None:
    st.info("waiting for upload")
    st.stop()

st.image(upload, caption="input")
st.warning("model wiring not done yet")
