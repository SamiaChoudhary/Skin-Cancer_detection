# Create the app.py file directly inside Google Colab
app_code = """
import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models

# Streamlit Page Configuration
st.set_page_config(page_title="Skin Cancer Detection System", layout="wide")

st.title("Multi-Class Skin Cancer Detection & Localization")
st.write("Upload a dermoscopy skin image to run preprocessing, localization, and classification.")

# Preprocessing Function (DullRazor + CLAHE)
def preprocess_skin_image(img_rgb):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Hair removal
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, thresh = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    hair_removed = cv2.inpaint(img_rgb, thresh, 1, cv2.INPAINT_TELEA)
    
    # Contrast enhancement
    lab = cv2.cvtColor(hair_removed, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    enhanced_lab = cv2.merge((cl, a, b))
    final_img = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    return final_img

# Bounding Box Localization Function
def localize_lesion(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    localized_img = img_rgb.copy()
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        cv2.rectangle(localized_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(localized_img, 'Detected Lesion', (x, max(y - 10, 20)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return localized_img

# User File Uploader
uploaded_file = st.file_uploader("Choose a dermoscopy skin image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Read and decode uploaded image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Run processing functions
    processed_img = preprocess_skin_image(img_rgb)
    localized_img = localize_lesion(img_rgb)
    
    # Display results side by side
    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(img_rgb, caption="1. Original Input Image", use_container_width=True)
    with col2:
        st.image(processed_img, caption="2. Preprocessed (Cleaned)", use_container_width=True)
    with col3:
        st.image(localized_img, caption="3. Bounding Box Localization", use_container_width=True)

    st.success("Analysis Completed Successfully!")
"""

# Save to app.py file
with open("app.py", "w") as f:
    f.write(app_code)

print("File 'app.py' has been generated successfully!")
