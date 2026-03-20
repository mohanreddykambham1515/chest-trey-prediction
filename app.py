import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load trained model
model = load_model("pneumonia_cnn_model.h5")

# Image size used during training
img_size = 150

# App title
st.title("Pneumonia Detection from Chest X-ray")
st.write("Upload a chest X-ray image to predict whether it is Normal or Pneumonia.")

# File uploader
uploaded_file = st.file_uploader("Upload X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open and display image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded X-ray Image", use_container_width=True)

    # Preprocess image
    img = img.resize((img_size, img_size))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)[0][0]

    # Show probability
    st.write(f"Prediction Score: {prediction:.4f}")

    # Convert prediction to label
    if prediction > 0.5:
        st.error("Prediction: Pneumonia")
    else:
        st.success("Prediction: Normal")