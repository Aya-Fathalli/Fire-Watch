"""FireWatch — démo interactive de détection de fumée et de feu.

Usage (depuis la racine du dépôt) :
    streamlit run app/streamlit_app.py

- Mode Image : une ou plusieurs images -> boîtes, scores, alerte.
- Mode Vidéo : une vidéo -> analyse d'une image sur N, courbe de confiance, premier instant d'alerte.
Le seuil par défaut (0,15) est celui retenu par la calibration (voir README, section 8.4).
"""

import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "models" / "firewatch_yolov8n.pt"
CALIBRATED_THRESHOLD = 0.15

st.set_page_config(page_title="FireWatch", page_icon="🔥", layout="wide")
st.title("FireWatch, Détection de fumée et de feu")
st.caption("YOLOv8n fine-tuné sur D-Fire · mAP50 = 0,736 sur le jeu de test · seuil d'alerte calibré à 0,15")


@st.cache_resource
def get_model(path: str):
    return YOLO(path)


# ---------- Barre latérale ----------
weights_found = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "models").rglob("*.pt"))
st.sidebar.header("Paramètres")
if weights_found:
    default_idx = weights_found.index(str(DEFAULT_WEIGHTS.relative_to(ROOT))) if DEFAULT_WEIGHTS.exists() else 0
    weights = st.sidebar.selectbox("Modèle", weights_found, index=default_idx)
    weights_path = str(ROOT / weights)
else:
    weights_path = st.sidebar.text_input("Chemin des poids (.pt)", str(DEFAULT_WEIGHTS))

conf = st.sidebar.slider("Seuil d'alerte (confiance minimale)", 0.05, 0.90, CALIBRATED_THRESHOLD, 0.05)
st.sidebar.caption(
    "0,15 = seuil retenu par la calibration : 96 % des images de feu détectées, 4,4 % de fausses alarmes "
    "sur le jeu de test. 0,25 = valeur par défaut d'Ultralytics."
)
mode = st.sidebar.radio("Mode", ["Image", "Vidéo"])

if not Path(weights_path).exists():
    st.error(f"Poids introuvables : `{weights_path}`. Placez `best.pt` dans `models/firewatch_yolov8n.pt`.")
    st.stop()

model = get_model(weights_path)


def detections_table(result):
    rows = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        rows.append({
            "Classe": model.names[int(box.cls)],
            "Confiance": round(float(box.conf), 3),
            "Boîte (x1, y1, x2, y2)": f"{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}",
        })
    return pd.DataFrame(rows)


# ---------- Mode Image ----------
if mode == "Image":
    files = st.file_uploader("Charger une ou plusieurs images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    for f in files or []:
        image = np.array(Image.open(f).convert("RGB"))
        t0 = time.perf_counter()
        result = model.predict(image[:, :, ::-1], conf=conf, verbose=False)[0]  # le modèle attend du BGR
        dt = (time.perf_counter() - t0) * 1000

        st.subheader(f.name)
        col1, col2 = st.columns([3, 2])
        col1.image(result.plot()[:, :, ::-1], caption=f"Détections (inférence : {dt:.0f} ms)")
        with col2:
            if len(result.boxes):
                labels = sorted({model.names[int(c)] for c in result.boxes.cls})
                st.error(f"🚨 ALERTE : {len(result.boxes)} détection(s) — {', '.join(labels)}")
                st.dataframe(detections_table(result), hide_index=True)
            else:
                st.success("Aucune fumée ni flamme détectée au-dessus du seuil.")

# ---------- Mode Vidéo ----------
else:
    vid = st.file_uploader("Charger une vidéo", type=["mp4", "avi", "mov", "mkv"])
    n_frames = st.sidebar.slider("Nombre d'images analysées", 10, 120, 40, 10)
    if vid:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(vid.name).suffix) as tmp:
            tmp.write(vid.read())
        cap = cv2.VideoCapture(tmp.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        step = max(total // n_frames, 1)

        timeline, alerts, progress = [], [], st.progress(0.0, "Analyse de la vidéo…")
        for i, idx in enumerate(range(0, total, step)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                break
            result = model.predict(frame, conf=0.05, verbose=False)[0]
            confs = result.boxes.conf.cpu().numpy()
            best = float(confs.max()) if len(confs) else 0.0
            timeline.append({"Temps (s)": round(idx / fps, 1), "Confiance max": best})
            if best >= conf and len(alerts) < 6:
                keep = result.boxes.conf >= conf
                result.boxes = result.boxes[keep]
                alerts.append((idx / fps, result.plot()[:, :, ::-1]))
            progress.progress(min((i + 1) / n_frames, 1.0), "Analyse de la vidéo…")
        cap.release()
        progress.empty()

        df = pd.DataFrame(timeline)
        st.line_chart(df, x="Temps (s)", y="Confiance max")
        st.caption(f"Ligne d'alerte : confiance ≥ {conf:.2f}")
        if alerts:
            st.error(f"🚨 Première alerte à {alerts[0][0]:.1f} s")
            cols = st.columns(3)
            for k, (t, img) in enumerate(alerts):
                cols[k % 3].image(img, caption=f"{t:.1f} s")
        else:
            st.success("Aucune alerte sur les images analysées.")
