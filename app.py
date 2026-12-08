"""
PPE Object Detection – Streamlit app
Lab Assignment 2 · Tarik Omer (UID 56922)

Loads the fine-tuned YOLO11n weights (best.pt) trained on the Ultralytics
Construction-PPE dataset and detects PPE items in uploaded images.
"""
import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="PPE Detector · YOLO11n", page_icon="🦺", layout="wide")

# Where the fine-tuned weights come from:
#   1) local file models/best.pt (or best.pt) if present, else
#   2) Hugging Face Hub model repo given by the MODEL_REPO env variable.
LOCAL_CANDIDATES = [Path("models/best_v2.pt"), Path("models/best.pt"), Path("best.pt")]
MODEL_REPO = os.getenv("MODEL_REPO", "")          # e.g. "username/yolo11n-construction-ppe"
MODEL_FILE = os.getenv("MODEL_FILE", "best.pt")


def assemble_split_weights() -> None:
    """The weights are stored as models/best_v2.pt.part0, part1, … (GitHub web-upload size limit).
    Join the parts back into models/best_v2.pt on first start."""
    target = Path("models/best_v2.pt")
    parts = sorted(Path("models").glob("best_v2.pt.part*"))
    if not target.exists() and parts:
        with open(target, "wb") as out:
            for p in parts:
                out.write(p.read_bytes())


@st.cache_resource(show_spinner="Loading fine-tuned YOLO11n model…")
def load_model() -> YOLO:
    assemble_split_weights()
    for p in LOCAL_CANDIDATES:
        if p.exists():
            return YOLO(str(p))
    if MODEL_REPO:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, token=os.getenv("HF_TOKEN"))
        return YOLO(path)
    st.error("Fine-tuned weights not found. Put best.pt in models/ or set MODEL_REPO.")
    st.stop()


model = load_model()

# Opposite classes cannot both be true for the same spot (e.g. "vest" and "no_vest").
CONFLICT_PAIRS = [("helmet", "no_helmet"), ("vest", "no_vest"), ("gloves", "no_gloves"),
                  ("boots", "no_boots"), ("goggles", "no_goggle")]


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def resolve_ppe_conflicts(result, names, overlap=0.3):
    """When a PPE item and its 'missing' class overlap (IoU > overlap), keep only the more confident box."""
    if len(result.boxes) < 2:
        return result
    cls = [names[int(c)] for c in result.boxes.cls]
    conf = result.boxes.conf.tolist()
    xyxy = result.boxes.xyxy.tolist()
    drop = set()
    for a, b in CONFLICT_PAIRS:
        for i, ci in enumerate(cls):
            for j, cj in enumerate(cls):
                if ci == a and cj == b and _iou(xyxy[i], xyxy[j]) > overlap:
                    drop.add(j if conf[i] >= conf[j] else i)
    keep = [k for k in range(len(cls)) if k not in drop]
    return result[keep] if drop else result

# ---------------- Sidebar ----------------
st.sidebar.header("⚙️ Settings")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
iou = st.sidebar.slider("IoU threshold (NMS)", 0.1, 0.9, 0.45, 0.05)
st.sidebar.markdown("**Model:** YOLO11n fine-tuned on Construction-PPE")
st.sidebar.markdown("**Classes:** " + ", ".join(model.names.values()))
st.sidebar.caption("Dataset: Ultralytics Construction-PPE (CC BY 4.0)")

# ---------------- Main ----------------
st.title("🦺 Construction PPE Detection")
st.write("Upload a construction-site image. The fine-tuned YOLO11n model finds PPE items "
         "(helmets, vests, gloves, boots, goggles) and people missing them.")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded is None:
    st.info("👆 Upload an image to start.")
    st.stop()

image = Image.open(uploaded).convert("RGB")

t0 = time.perf_counter()
result = model.predict(image, conf=conf, iou=iou, verbose=False)[0]  # PIL input = RGB; plot() returns BGR
result = resolve_ppe_conflicts(result, model.names)
elapsed_ms = (time.perf_counter() - t0) * 1000

annotated = Image.fromarray(result.plot()[:, :, ::-1])  # BGR -> RGB

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original image")
    st.image(image, width="stretch")
with col2:
    st.subheader("Detections")
    st.image(annotated, width="stretch")

boxes = result.boxes
n = len(boxes)
m1, m2, m3 = st.columns(3)
m1.metric("Total objects detected", n)
m2.metric("Distinct classes", len(set(boxes.cls.tolist())) if n else 0)
m3.metric("Inference time", f"{elapsed_ms:.0f} ms")

if n:
    df = pd.DataFrame({
        "Label": [model.names[int(c)] for c in boxes.cls],
        "Confidence": [round(float(c), 3) for c in boxes.conf],
        "Box (x1, y1, x2, y2)": [tuple(int(v) for v in b) for b in boxes.xyxy.tolist()],
    }).sort_values("Confidence", ascending=False).reset_index(drop=True)
    df.index += 1

    st.subheader("Detected objects")
    st.dataframe(df, width="stretch")

    st.subheader("Count per class")
    st.bar_chart(df["Label"].value_counts())
else:
    st.warning("No objects detected at this confidence threshold. Try lowering it in the sidebar.")

buf = io.BytesIO()
annotated.save(buf, format="PNG")
st.download_button("⬇️ Download result image", buf.getvalue(),
                   file_name=f"detected_{Path(uploaded.name).stem}.png", mime="image/png")
