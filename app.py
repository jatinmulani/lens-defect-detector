import sys
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from src.logger import logging
from src.exception import CustomException
from src.detect import detect_image, load_model

@st.cache_resource
def get_model():
    try:
        return load_model()
    except Exception as e:
        raise CustomException(e, sys)

def main():
    try:
        st.set_page_config(page_title="Lens Defect Detection")
        st.title("Lens Defect Detection")
        uploaded = st.file_uploader("Upload a lens image", type=["jpg", "jpeg", "png", "bmp", "webp"])
        conf = st.slider("Confidence threshold", 0.3, 0.4, 0.35, 0.01)
        clahe = st.checkbox("Apply CLAHE")
        weights = Path("models/best.pt")
        if not weights.is_file():
            st.error("Model weights are missing. Add the dataset and run the training command from README.md.")
        if uploaded is not None:
            img = cv2.imdecode(np.frombuffer(uploaded.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Could not read uploaded image")
            logging.info("[app] image uploaded: %s", uploaded.name)
            if st.button("Inspect lens", disabled=not weights.is_file()):
                annotated, status, count = detect_image(img, conf, clahe, get_model())
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch", alt=f"Lens inspection result: {status}, {count} defects detected")
                st.subheader(f"{status} — {count} defect(s)")
                logging.info("[app] inspection result: %s, defects=%s", status, count)
    except Exception as e:
        raise CustomException(e, sys)

main()
