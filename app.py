"""
Mars Terrain Analysis - Streamlit Web Application
============================================
Interactive ML demo for Mars rover terrain analysis.

Run with: streamlit run app.py
"""

import streamlit as st
import os
import glob
import numpy as np
import cv2
from PIL import Image
import joblib
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from skimage.filters import prewitt_h, prewitt_v
from skimage.morphology import erosion, dilation, opening, closing, disk

# Page configuration
st.set_page_config(
    page_title="Mars Terrain Analysis",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths
OUTPUT_DIR = "./output"
DATASET_PATH = "./dataset"

# Load models
@st.cache_resource
def load_models():
    try:
        clf = joblib.load(os.path.join(OUTPUT_DIR, "mars_terrain_classifier.pkl"))
        scaler = joblib.load(os.path.join(OUTPUT_DIR, "mars_feature_scaler.pkl"))
        return clf, scaler
    except:
        return None, None

clf, scaler = load_models()


def find_images(base_path, max_images=50):
    results = []
    for sol_dir in sorted(glob.glob(os.path.join(base_path, "sol_*"))):
        for cam_dir in sorted(glob.glob(os.path.join(sol_dir, "*"))):
            for p in sorted(glob.glob(os.path.join(cam_dir, "*.jpg"))):
                results.append({"path": p, "name": os.path.basename(p)})
    return results[:max_images]


def load_image(img_path, size=(256, 256)):
    img_pil = Image.open(img_path).convert("RGB")
    img_np = np.array(img_pil)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    img_bgr = cv2.resize(img_bgr, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32) / 255.0
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_bgr, gray, gray_f, img_rgb


def apply_filters(gray_img):
    u8 = (gray_img * 255).clip(0, 255).astype(np.uint8)
    return {
        "gaussian": cv2.GaussianBlur(u8, (7, 7), 1.5).astype(np.float32) / 255.0,
        "median": cv2.medianBlur(u8, 5).astype(np.float32) / 255.0,
        "sobel": np.hypot(
            cv2.Sobel(u8, cv2.CV_64F, 1, 0, ksize=3),
            cv2.Sobel(u8, cv2.CV_64F, 0, 1, ksize=3)
        ).astype(np.float32),
        "prewitt": np.hypot(prewitt_h(gray_img), prewitt_v(gray_img)).astype(np.float32)
    }


def apply_morphology(gray):
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = (binary > 0).astype(np.uint8)
    se = disk(3)
    return {
        "erosion": erosion(binary, se).astype(np.float32),
        "dilation": dilation(binary, se).astype(np.float32),
        "opening": opening(binary, se).astype(np.float32),
        "closing": closing(binary, se).astype(np.float32)
    }


def kmeans_segment(img_bgr, k=4):
    pixels = img_bgr.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    seg = centers[labels.flatten()].reshape(img_bgr.shape)
    return cv2.cvtColor(seg, cv2.COLOR_BGR2RGB), labels.reshape(img_bgr.shape[:2]), centers


def extract_features(image, edge_image, patch_size=32, step=32):
    features = []
    h, w = image.shape[:2]
    for y in range(0, h - patch_size, step):
        for x in range(0, w - patch_size, step):
            patch = image[y:y+patch_size, x:x+patch_size]
            edge_patch = edge_image[y:y+patch_size, x:x+patch_size]
            features.append([np.mean(patch), np.std(patch), np.sum(edge_patch) / (255.0 * patch_size * patch_size)])
    return np.array(features)


def classify_terrain(gray_f, clf, scaler):
    edge = cv2.Canny((gray_f * 255).astype(np.uint8), 100, 200).astype(np.float32) / 255.0
    features = extract_features(gray_f, edge)
    features_scaled = scaler.transform(features)
    predictions = clf.predict(features_scaled)
    smooth_pct = np.sum(predictions == 0) / len(predictions) * 100
    rocky_pct = np.sum(predictions == 1) / len(predictions) * 100
    return {"smooth": smooth_pct, "rocky": rocky_pct, "predictions": len(predictions)}


# ============ MAIN APP ============
def main():
    st.title("Mars Terrain Analysis")
    st.markdown("**NASA Curiosity Rover — Computer Vision & ML Pipeline**")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        data_source = st.radio("Image Source:", ["Dataset", "Upload"])
        
        if data_source == "Dataset":
            images = find_images(DATASET_PATH)
            if images:
                idx = st.selectbox("Select Image", range(len(images)), format_func=lambda i: images[i]["name"])
                img_bgr, gray, gray_f, img_rgb = load_image(images[idx]["path"])
            else:
                st.error("No images found!")
                return
        else:
            uploaded = st.file_uploader("Upload Image", type=["jpg", "png"])
            if uploaded:
                img_bgr, gray, gray_f, img_rgb = load_image(uploaded)
            else:
                st.info("Upload an image")
                return
        
        st.divider()
        st.caption("Model: Logistic Regression")
        if clf:
            st.success("Model loaded")
        else:
            st.warning("Model not found")
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Filters", "Morphology", "K-Means", "ML"])
    
    with tab1:
        st.header("Image Overview")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(img_rgb, caption="Original", use_container_width=True)
        with col2:
            st.image(gray, caption="Grayscale", clamp=True, use_container_width=True)
        with col3:
            st.image(gray_f, caption="Normalized", clamp=True, use_container_width=True)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Size", f"{gray.shape[0]}x{gray.shape[1]}")
        with col2:
            st.metric("Mean", f"{gray.mean():.1f}")
        with col3:
            st.metric("Std", f"{gray.std():.1f}")
        with col4:
            st.metric("Range", f"{gray.min()}-{gray.max()}")
    
    with tab2:
        st.header("Spatial Filters")
        filters = apply_filters(gray_f)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(filters["sobel"], caption="Sobel Edges", clamp=True, use_container_width=True)
        with col2:
            st.image(filters["prewitt"], caption="Prewitt Edges", clamp=True, use_container_width=True)
        
        col3, col4 = st.columns(2)
        with col3:
            st.image(filters["gaussian"], caption="Gaussian Blur", clamp=True, use_container_width=True)
        with col4:
            st.image(filters["median"], caption="Median Filter", clamp=True, use_container_width=True)
    
    with tab3:
        st.header("Morphological Operations")
        morph = apply_morphology(gray)
        
        cols = st.columns(5)
        with cols[0]:
            st.image((gray > 0).astype(float), caption="Binary", clamp=True, use_container_width=True)
        with cols[1]:
            st.image(morph["erosion"], caption="Erosion", clamp=True, use_container_width=True)
        with cols[2]:
            st.image(morph["dilation"], caption="Dilation", clamp=True, use_container_width=True)
        with cols[3]:
            st.image(morph["opening"], caption="Opening", clamp=True, use_container_width=True)
        with cols[4]:
            st.image(morph["closing"], caption="Closing", clamp=True, use_container_width=True)
    
    with tab4:
        st.header("K-Means Clustering")
        seg_img, labels, centers = kmeans_segment(img_bgr, k=4)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(img_rgb, caption="Original", use_container_width=True)
        with col2:
            st.image(seg_img, caption="K-Means (k=4)", use_container_width=True)
        
        st.subheader("Cluster Distribution")
        counts = [np.sum(labels == c) for c in range(4)]
        total = sum(counts)
        for i, count in enumerate(counts):
            pct = count / total * 100
            st.progress(pct / 100, text=f"Cluster {i}: {pct:.1f}%")
    
    with tab5:
        st.header("ML Classification")
        
        if clf and scaler:
            result = classify_terrain(gray_f, clf, scaler)
            
            col1, col2 = st.columns(2)
            with col1:
                st.image(img_rgb, caption="Original", use_container_width=True)
            with col2:
                edge = cv2.Canny(gray, 100, 200)
                st.image(edge, caption="Edges", clamp=True, use_container_width=True)
            
            st.divider()
            r1, r2, r3 = st.columns(3)
            with r1:
                st.metric("Smooth", f"{result['smooth']:.1f}%")
            with r2:
                st.metric("Rocky", f"{result['rocky']:.1f}%")
            with r3:
                st.metric("Patches", result['predictions'])
            
            if result['rocky'] > result['smooth']:
                st.warning("Rocky terrain dominant - careful navigation")
            else:
                st.success("Mostly smooth terrain - safe for rover")
        else:
            st.error("Model not loaded")
    
    st.markdown("---")
    st.caption("Built with Python + Streamlit | Dataset: NASA Curiosity Rover")


if __name__ == "__main__":
    main()