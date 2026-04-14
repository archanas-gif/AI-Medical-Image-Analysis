import streamlit as st
import numpy as np
import os
from PIL import Image
from tensorflow.keras.models import load_model

# ==============================
# LOAD MODEL
# ==============================

MODEL_PATH = "models/my_model.keras"   # ✅ same as train.py

model = None

if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
    st.success("✅ Model loaded successfully")
else:
    st.error("❌ Model not found! Train model first.")

# ==============================
# IMAGE PREPROCESSING
# ==============================

def preprocess_image(img):
    img = img.convert("RGB")          # ensure 3 channels
    img = img.resize((224, 224))      # ✅ IMPORTANT FIX
    img = np.array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# ==============================
# UI
# ==============================

st.title("🩺 AI Medical Image Analysis")

uploaded_file = st.file_uploader("Upload Chest X-ray Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Analyze Image"):

        if model is None:
            st.error("❌ Model not loaded. Cannot predict.")
        else:
            img_array = preprocess_image(image)

            prediction = model.predict(img_array)[0][0]

            # ==============================
            # RESULT
            # ==============================

            st.subheader("Diagnosis Result")

            if prediction > 0.5:
                st.error("🦠 Prediction: Pneumonia")
                st.write(f"Confidence: {prediction*100:.2f}%")
                st.warning("⚠️ Signs of lung infection detected")
            else:
                st.success("✅ Prediction: Normal")
                st.write(f"Confidence: {(1 - prediction)*100:.2f}%")
                st.success("✔ Lungs appear normal")