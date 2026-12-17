"""Démo FireWatch : détection de fumée et de feu sur une image chargée.

Usage :
    streamlit run app/streamlit_app.py
"""

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

DEFAULT_WEIGHTS = "models/yolov8n_dfire_640/weights/best.pt"

st.set_page_config(page_title="FireWatch", page_icon="🔥")
st.title("🔥 FireWatch — Détection de fumée et de feu")

weights = st.sidebar.text_input("Chemin des poids", DEFAULT_WEIGHTS)
conf = st.sidebar.slider("Seuil de confiance", 0.05, 0.95, 0.25, 0.05)


@st.cache_resource
def get_model(path):
    return YOLO(path)


uploaded = st.file_uploader("Charger une image", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    model = get_model(weights)
    result = model.predict(np.array(image), conf=conf, verbose=False)[0]
    st.image(result.plot()[:, :, ::-1], caption="Détections", use_container_width=True)

    if len(result.boxes):
        labels = [model.names[int(c)] for c in result.boxes.cls]
        st.error(f"⚠️ Alerte : {len(labels)} détection(s) — {', '.join(sorted(set(labels)))}")
    else:
        st.success("Aucune fumée ni flamme détectée.")
