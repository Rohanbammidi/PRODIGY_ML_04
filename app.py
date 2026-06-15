import streamlit as st
import numpy as np
import cv2
import pickle
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from PIL import Image

# ── Load model and labels ──────────────────────────────────────────────────────
model = load_model("model/gesture_model.keras")

with open("model/gesture_labels.pkl", "rb") as f:
    raw_labels = pickle.load(f)

# Convert folder names like "01_palm" → "Palm" for display
categories = [name.split("_", 1)[1].replace("_", " ").title() for name in raw_labels]

IMG_SIZE = 64

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("✋ Hand Gesture Recognition App")
menu = st.sidebar.selectbox("Menu", ["Predict", "Performance"])

# ── PREDICT ───────────────────────────────────────────────────────────────────
if menu == "Predict":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
    if uploaded:
        img = Image.open(uploaded)
        st.image(img, use_container_width=True)

        img_arr = np.array(img)
        if len(img_arr.shape) == 3:
            img_arr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
        img_arr = cv2.resize(img_arr, (IMG_SIZE, IMG_SIZE))
        img_arr = img_arr / 255.0
        img_arr = img_arr.reshape(1, IMG_SIZE, IMG_SIZE, 1)

        pred = model.predict(img_arr)
        idx  = int(np.argmax(pred))
        conf = float(np.max(pred))

        st.success(f"Gesture: **{categories[idx]}**")
        st.info(f"Confidence: {conf * 100:.2f}%")

# ── PERFORMANCE ───────────────────────────────────────────────────────────────
else:
    st.subheader("Training Accuracy & Loss")

    with open("model/history.pkl", "rb") as f:
        history = pickle.load(f)

    fig1, ax1 = plt.subplots()
    ax1.plot(history["accuracy"],     label="Train Accuracy")
    ax1.plot(history["val_accuracy"], label="Val Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    ax2.plot(history["loss"],     label="Train Loss")
    ax2.plot(history["val_loss"], label="Val Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    st.pyplot(fig2)