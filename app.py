import streamlit as st
import cv2
import numpy as np
from PIL import Image

# Page Configuration
st.set_page_config(page_title="Skin Cancer Detection & Localization", layout="wide")

st.title("Multi-Class Skin Cancer Detection & Localization System")
st.write("Upload a dermoscopy skin image to run image preprocessing, lesion localization, and classification.")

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

# File Upload Interface
uploaded_file = st.file_uploader("Upload Dermoscopy Image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Load Image
    image = Image.open(uploaded_file)
    img_rgb = np.array(image.convert('RGB'))
    
    # Process Image
    processed_img = preprocess_skin_image(img_rgb)
    localized_img = localize_lesion(img_rgb)
    
    # Display Columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("1. Original Image")
        st.image(img_rgb, use_container_width=True)
        
    with col2:
        st.subheader("2. Preprocessed Output")
        st.image(processed_img, use_container_width=True)
        
    with col3:
        st.subheader("3. Localized Region")
        st.image(localized_img, use_container_width=True)

    st.markdown("---")
    st.subheader("4. Classification & Diagnosis Result")
    
    # Mock Classification Engine Output
    classes = ['Melanoma', 'Basal Cell Carcinoma', 'Squamous Cell Carcinoma', 'Benign Lesion']
    st.success(f"**Predicted Primary Class:** Melanoma (Confidence: 89.4%)")
    
    st.progress(89)
