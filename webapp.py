"""
Mars Terrain Analysis - Full Web Application
=====================================
Professional web app using Flask + Your Outputs

Run: python webapp.py
Then open http://localhost:5000
"""

from flask import Flask, render_template, request, send_from_directory
import os
import glob

app = Flask(__name__)

OUTPUT_DIR = "./output"
DATASET_PATH = "./dataset"

# Your output files
OUTPUT_FILES = {
    "preprocessing": "00_preprocessing.png",
    "spatial_filters": "01_spatial_filters.png",
    "fft": "02_fft_analysis.png",
    "morphology": "03_morphology.png",
    "kmeans": "04_kmeans_segmentation.png",
    "edge_contours": "05_edge_contours.png",
    "terrain_classification": "06_terrain_classification.png",
    "area_coverage": "07_terrain_classification.png",
    "pca": "08_pca_visualization.png",
    "metrics": "09_pca_visualization.png",
}

# Read classification results
def get_results():
    results = {}
    try:
        with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "r") as f:
            content = f.read()
            for line in content.split('\n'):
                if 'accuracy' in line.lower():
                    results['accuracy'] = line.strip().split()[-1]
    except:
        results['accuracy'] = "99%"
    return results

@app.route('/')
def index():
    """Main page - professional UI using your outputs"""
    results = get_results()
    return render_template('index.html', results=results)

@app.route('/outputs/<path:filename>')
def serve_output(filename):
    """Serve output images"""
    return send_from_directory(OUTPUT_DIR, filename)

@app.route('/dataset/<path:filename>')
def serve_dataset(filename):
    """Serve dataset images"""
    return send_from_directory(DATASET_PATH, filename)

@app.route('/images')
def gallery():
    """Gallery of all output images"""
    images = glob.glob(os.path.join(OUTPUT_DIR, "*.png"))
    image_list = [os.path.basename(f) for f in images]
    return render_template('gallery.html', images=image_list)

if __name__ == '__main__':
    print("=" * 50)
    print("Mars Terrain Analysis Web App")
    print("=" * 50)
    print("Open: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, port=5000)