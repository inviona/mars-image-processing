# Mars Terrain Analysis

A complete computer vision and machine learning pipeline for analyzing NASA Curiosity Rover images to classify Martian surface terrain.

## Overview

This project demonstrates:
- **Traditional Computer Vision**: Spatial filters, FFT frequency analysis, morphological operations
- **Machine Learning**: K-Means clustering, Logistic Regression classification
- **Professional Web Interface**: Flask web app with your visualizations

## Project Structure

```
mars-image-processing/
├── webapp.py                 # Flask web application
├── app.py                   # Streamlit ML demo app
├── mars_pipeline.py         # Original CV pipeline script
├── mars_terrain_analysis_real.ipynb  # Jupyter notebook
├── templates/
│   └── index.html          # Website template
├── dataset/                # NASA Curiosity images
│   └── sol_*/              # Organized by sol/camera
├── output/                 # Generated visualizations
│   ├── 00_*.png          # Preprocessing
│   ├── 01_*.png          # Spatial filters
│   ├── 02_*.png          # FFT analysis
│   ├── 03_*.png          # Morphology
│   ├── 04_*.png          # K-Means
│   ├── 05_*.png          # Edge detection
│   ├── 06_*.png          # Patch features
│   ├── 07_*.png          # Classification
│   ├── 08_*.png          # Area coverage
│   ├── 09_*.png          # PCA visualization
│   └── 10_*.png          # Metrics
└── README.md              # This file
```

## Dataset

- **Source**: NASA Curiosity Rover (NAVCAM, FHAZ, RHAZ cameras)
- **Images**: 500+ rover images
- **Format**: JPG in nested sol/camera folders

## Pipeline Stages

### 1. Preprocessing
- Load JPEG images
- Resize to 256×256
- Convert to grayscale
- Normalize to [0,1]

### 2. Computer Vision
- **Spatial Filters**: Gaussian blur, Median filter, Sobel, Prewitt
- **FFT Analysis**: Low-pass/high-pass filtering
- **Morphology**: Erosion, Dilation, Opening, Closing

### 3. Machine Learning
- **K-Means**: Unsupervised segmentation (k=4)
- **Feature Extraction**: Mean, std, edge density per patch
- **Classifier**: Logistic Regression (Smooth vs Rocky)

## Results

| Metric | Value |
|--------|-------|
| Classification Accuracy | 99% |
| Terrain Classes | 4 (K-Means) |
| Output Visualizations | 11 |
| Rover Images | 500+ |

## Running the Project

### Option 1: Flask Web App (Recommended)
```bash
pip install flask
python webapp.py
# Open http://localhost:5000
```

### Option 2: Streamlit ML Demo
```bash
pip install streamlit
python -m streamlit run app.py
# Open http://localhost:8501
```

### Option 3: Jupyter Notebook
```bash
jupyter notebook mars_terrain_analysis_real.ipynb
```

## Requirements

```
opencv-python
scikit-image
scikit-learn
scipy
matplotlib
numpy
flask
streamlit
joblib
Pillow
```

## Output Visualizations

1. **00_preprocessing.png** - Original, grayscale, normalized
2. **01_spatial_filters.png** - Gaussian, Median, Sobel, Prewitt
3. **02_fft_analysis.png** - FFT spectrum, frequency filtering
4. **03_morphology.png** - Erosion, Dilation, Opening, Closing
5. **04_kmeans_segmentation.png** - K-Means clustering results
6. **05_edge_contours.png** - Canny edges and contours
7. **06_patch_features.png** - Patch-based feature extraction
8. **07_terrain_classification.png** - ML terrain classification
9. **08_area_coverage.png** - Smooth vs Rocky percentages
10. **09_pca_visualization.png** - PCA feature space projection
11. **10_metrics_summary.png** - Model performance metrics

## Key Concepts Demonstrated

- **Image Processing**: Filtering, FFT, morphology
- **Segmentation**: Thresholding, K-Means clustering
- **Feature Engineering**: Patch-based features
- **ML Classification**: Logistic Regression
- **Dimensionality Reduction**: PCA visualization
- **Model Evaluation**: Accuracy, precision, recall

## Technical Details

- **Image Size**: 256×256 pixels
- **Patch Size**: 32×32 pixels
- **Features**: 3 (mean, std, edge density)
- **Training Patches**: 6,388
- **Model**: Logistic Regression

## Built With

- Python 3.11
- OpenCV - Image processing
- scikit-image - Morphological operations
- scikit-learn - Machine learning
- Flask - Web framework
- Streamlit - ML demo UI

## Author

Inviona Hoxha 

## License

For educational purposes.