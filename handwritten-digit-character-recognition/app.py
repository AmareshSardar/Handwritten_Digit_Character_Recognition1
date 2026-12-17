"""Streamlit Web UI for Handwritten Digit & Character Recognition."""

import os
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from src.model import MNIST_LABELS
from src.preprocess import preprocess_image, segment_characters


st.set_page_config(
    page_title="Handwritten Digit & Character Recognition",
    layout="wide",
)

st.title("Handwritten Digit & Character Recognition System")
st.write(
    "Upload a scanned handwritten image or form snippet to inspect the preprocessing "
    "pipeline (noise removal, binarization, contour segmentation) and classify each digit."
)

MODEL_PATH = "models/handwriting_cnn.keras"


@st.cache_resource
def load_recognition_model(path: str):
    return tf.keras.models.load_model(path)


with st.sidebar:
    st.header("Preprocessing Controls")
    blur_kernel = st.slider("Gaussian Blur Kernel", min_value=3, max_value=9, value=5, step=2)
    use_adaptive = st.checkbox("Use Adaptive Thresholding (for uneven lighting)", value=False)
    min_area = st.slider("Minimum Contour Area", min_value=20, max_value=300, value=40, step=10)

if not os.path.exists(MODEL_PATH):
    st.warning(
        f"Trained model not found at `{MODEL_PATH}`. Please run `python train.py` first."
    )
    st.stop()

model = load_recognition_model(MODEL_PATH)

uploaded_file = st.file_uploader("Upload an image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    pil_image = Image.open(uploaded_file).convert("RGB")
    img_rgb = np.array(pil_image)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    stages = preprocess_image(img_bgr, blur_kernel=blur_kernel, use_adaptive=use_adaptive)
    segments = segment_characters(stages["cleaned"], min_area=min_area)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("1. Original Image")
        st.image(img_rgb, use_container_width=True)
    with col2:
        st.subheader("2. Denoised & Binarized")
        st.image(stages["cleaned"], use_container_width=True)

    annotated = img_rgb.copy()
    results = []
    for (x, y, w, h), char_img in segments:
        probs = model.predict(np.expand_dims(char_img, axis=0), verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx]) * 100.0
        label = MNIST_LABELS[pred_idx]
        results.append((label, conf))

        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 180, 0), 2)
        cv2.putText(
            annotated,
            f"{label} ({conf:.0f}%)",
            (x, max(16, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 40, 40),
            2,
        )

    with col3:
        st.subheader("3. Segmented & Recognized")
        st.image(annotated, use_container_width=True)

    if results:
        recognized_str = "".join(r[0] for r in results)
        st.success(f"**Recognized Output:** `{recognized_str}`")
        st.table(
            {
                "Position": list(range(1, len(results) + 1)),
                "Predicted Character": [r[0] for r in results],
                "Confidence (%)": [f"{r[1]:.2f}%" for r in results],
            }
        )
    else:
        st.info("No characters detected. Try adjusting the Minimum Contour Area or enabling Adaptive Thresholding.")
