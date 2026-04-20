"""
Mars Terrain Image Enhancement & Segmentation Pipeline
=======================================================
Processes Mars rover images through:
  1. Preprocessing (resize, normalize)
  2. Spatial filtering (Gaussian blur, Median, Sobel/Prewitt edge detection)
  3. Frequency filtering (FFT low-pass / high-pass)
  4. Morphological operations (erosion, dilation, opening, closing)
  5. Terrain segmentation (4 classes: Soil, Bedrock, Sand, Big Rock)
  6. Evaluation (IoU per class, pixel accuracy)
  7. Visualizations saved to ./output/

Dataset expected layout:
  data/
    images/   *.jpg / *.png   (raw rover images)
    masks/    *.png            (RGB-encoded: val R=G=B in {0,1,2,3,255})

Run:
    python mars_pipeline.py              # uses real data if present
    python mars_pipeline.py --demo       # generates synthetic demo data
"""

import argparse
import os
import glob
import warnings
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from skimage.morphology import (erosion, dilation, opening, closing,
                                disk, square)
from skimage.filters import prewitt_h, prewitt_v
from skimage import img_as_float, img_as_ubyte
from collections import defaultdict

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
IMG_SIZE   = (256, 256)        # resize target (H, W)
NUM_CLASSES = 4                # 0=Soil 1=Bedrock 2=Sand 3=BigRock
CLASS_NAMES = ["Soil", "Bedrock", "Sand", "Big Rock"]
CLASS_COLORS = [                # for visualization
    (0.55, 0.27, 0.07),        # Soil   – brown
    (0.50, 0.50, 0.50),        # Bedrock – grey
    (0.94, 0.82, 0.44),        # Sand   – tan
    (0.20, 0.20, 0.20),        # Big Rock – dark
]
OUT_DIR = "./output"

# ─────────────────────────────────────────────
# 0. Synthetic demo data generator
# ─────────────────────────────────────────────

def make_demo_data(n=4):
    """Creates synthetic Mars-like greyscale images + pixel masks."""
    os.makedirs("data/images", exist_ok=True)
    os.makedirs("data/masks",  exist_ok=True)
    rng = np.random.default_rng(42)

    for i in range(n):
        h, w = 512, 512
        # build a noise texture that looks vaguely like rocky terrain
        base = rng.integers(80, 200, (h, w), dtype=np.uint8)
        # add some large smooth regions
        for _ in range(12):
            cx, cy = rng.integers(0, w), rng.integers(0, h)
            r = rng.integers(30, 120)
            cv2.circle(base, (cx, cy), r,
                       int(rng.integers(40, 220)), -1)
        # gaussian smooth to look less digital
        img = cv2.GaussianBlur(base, (15, 15), 5)
        # add some noise
        noise = rng.integers(-20, 20, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # build segmentation mask (class per pixel)
        mask = np.zeros((h, w), dtype=np.uint8)
        # bright spots → bedrock (1)
        mask[img > 160] = 1
        # medium bright smooth areas → sand (2)
        smooth = cv2.GaussianBlur(img, (41, 41), 10)
        mask[(img > 110) & (img <= 160) & (smooth > 105)] = 2
        # very dark blobs → big rocks (3)
        mask[img < 70] = 3
        # rest stays 0 (soil)

        # save image as greyscale jpg
        cv2.imwrite(f"data/images/mars_{i:02d}.jpg", img)
        # save mask: store class value in R=G=B channel
        mask_rgb = np.stack([mask, mask, mask], axis=-1)
        cv2.imwrite(f"data/masks/mars_{i:02d}.png", mask_rgb)

    print(f"  Generated {n} synthetic image/mask pairs in data/")

# ─────────────────────────────────────────────
# 1. Data loading & preprocessing
# ─────────────────────────────────────────────

def load_mask(path):
    """Decode RGB-encoded mask → single-channel class array (0-3)."""
    raw = cv2.imread(path, cv2.IMREAD_COLOR)
    if raw is None:
        return None
    raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    # dataset encodes class as equal R=G=B value ∈ {0,1,2,3,255}
    class_map = raw[:, :, 0].copy().astype(np.int32)
    class_map[class_map == 255] = -1   # ignore label
    return class_map.astype(np.int32)

def preprocess(img_path, mask_path):
    """Load, resize, and normalize image; resize mask."""
    img  = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(img_path)

    img  = cv2.resize(img,  (IMG_SIZE[1], IMG_SIZE[0]),
                      interpolation=cv2.INTER_LINEAR)
    img_norm = img.astype(np.float32) / 255.0

    mask = None
    if mask_path and os.path.exists(mask_path):
        m = load_mask(mask_path)
        if m is not None:
            mask = cv2.resize(m.astype(np.float32),
                              (IMG_SIZE[1], IMG_SIZE[0]),
                              interpolation=cv2.INTER_NEAREST).astype(np.int32)
    return img_norm, mask

# ─────────────────────────────────────────────
# 2. Spatial filters
# ─────────────────────────────────────────────

def apply_gaussian(img, ksize=7, sigma=1.5):
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)

def apply_median(img, ksize=5):
    u8 = (img * 255).clip(0, 255).astype(np.uint8)
    return cv2.medianBlur(u8, ksize).astype(np.float32) / 255.0

def apply_sobel(img):
    u8 = (img * 255).clip(0, 255).astype(np.uint8)
    sx = cv2.Sobel(u8, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(u8, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(sx, sy)
    return (mag / mag.max()).astype(np.float32)

def apply_prewitt(img):
    ph = prewitt_h(img)
    pv = prewitt_v(img)
    mag = np.hypot(ph, pv)
    return (mag / (mag.max() + 1e-8)).astype(np.float32)

# ─────────────────────────────────────────────
# 3. Frequency-domain filters
# ─────────────────────────────────────────────

def fft_spectrum(img):
    """Return (magnitude_spectrum, F_shifted) for an image [0,1]."""
    F  = fft2(img)
    Fs = fftshift(F)
    mag = np.log1p(np.abs(Fs))
    return mag, Fs

def butter_mask(shape, cutoff, kind="low", order=2):
    """Butterworth filter mask in frequency domain."""
    h, w = shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    D = np.sqrt((X - cx)**2 + (Y - cy)**2)
    H = 1 / (1 + (D / cutoff)**(2 * order))
    return H if kind == "low" else 1 - H

def fft_lowpass(img, cutoff=30):
    mag_before, Fs = fft_spectrum(img)
    H  = butter_mask(img.shape, cutoff, "low")
    filtered_F = Fs * H
    result = np.real(ifft2(ifftshift(filtered_F))).astype(np.float32)
    result = np.clip(result, 0, 1)
    mag_after = np.log1p(np.abs(filtered_F))
    return result, mag_before, mag_after

def fft_highpass(img, cutoff=15):
    _, Fs = fft_spectrum(img)
    H = butter_mask(img.shape, cutoff, "high")
    filtered_F = Fs * H
    result = np.real(ifft2(ifftshift(filtered_F))).astype(np.float32)
    result = result - result.min()
    mx = result.max()
    if mx > 0:
        result /= mx
    return result

# ─────────────────────────────────────────────
# 4. Morphological operations
# ─────────────────────────────────────────────

def morph_demo(binary_mask, radius=3):
    """Apply and return all four morphological operations."""
    se = disk(radius)
    return {
        "erosion":  erosion(binary_mask,  se),
        "dilation": dilation(binary_mask, se),
        "opening":  opening(binary_mask,  se),
        "closing":  closing(binary_mask,  se),
    }

# ─────────────────────────────────────────────
# 5. Segmentation
# ─────────────────────────────────────────────

def segment_otsu(img):
    """Multi-class Otsu-style thresholding into 4 terrain classes."""
    u8 = (img * 255).clip(0, 255).astype(np.uint8)
    # Compute 3 thresholds dividing histogram into 4 bands
    hist, _ = np.histogram(u8.flatten(), 256, [0, 256])
    cumsum  = np.cumsum(hist)
    total   = u8.size
    # find threshold that best splits remaining pixels (greedy cascaded Otsu)
    def single_otsu(arr):
        t, _ = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return int(t)

    t1 = single_otsu(u8)
    low_part  = u8[u8 <= t1]
    high_part = u8[u8 >  t1]

    t0 = single_otsu(low_part)  if low_part.size  > 0 else t1 // 2
    t2 = single_otsu(high_part) if high_part.size > 0 else (t1 + 255) // 2

    seg = np.zeros_like(u8, dtype=np.int32)
    seg[u8 <= t0] = 0            # Soil (darkest)
    seg[(u8 > t0) & (u8 <= t1)] = 1   # Bedrock
    seg[(u8 > t1) & (u8 <= t2)] = 2   # Sand
    seg[u8 > t2]  = 3            # Big Rock (brightest)
    return seg

def segment_with_morph_cleanup(img, radius=2):
    """Segment then clean boundaries with morphological opening/closing."""
    seg = segment_otsu(img)
    cleaned = np.zeros_like(seg)
    se = disk(radius)
    for c in range(NUM_CLASSES):
        binary = (seg == c).astype(np.uint8)
        binary = opening(binary, se)
        binary = closing(binary, se)
        cleaned[binary == 1] = c
    return cleaned

# ─────────────────────────────────────────────
# 6. Evaluation
# ─────────────────────────────────────────────

def compute_iou(pred, gt, num_classes=NUM_CLASSES):
    """Per-class IoU and mean IoU. Ignores pixels where gt == -1."""
    valid = gt >= 0
    iou_per_class = []
    for c in range(num_classes):
        tp = np.sum((pred[valid] == c) & (gt[valid] == c))
        fp = np.sum((pred[valid] == c) & (gt[valid] != c))
        fn = np.sum((pred[valid] != c) & (gt[valid] == c))
        denom = tp + fp + fn
        iou_per_class.append(tp / denom if denom > 0 else float("nan"))
    miou = float(np.nanmean(iou_per_class))
    return iou_per_class, miou

def compute_accuracy(pred, gt):
    valid = gt >= 0
    if valid.sum() == 0:
        return float("nan")
    return float(np.mean(pred[valid] == gt[valid]))

# ─────────────────────────────────────────────
# 7. Visualisation helpers
# ─────────────────────────────────────────────

def colorize_seg(seg):
    """Map class indices to RGB image for display."""
    h, w = seg.shape
    out = np.zeros((h, w, 3), dtype=np.float32)
    for c, col in enumerate(CLASS_COLORS):
        mask = seg == c
        out[mask] = col
    return out

def save_fig(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path

def plot_spatial_filters(img, name):
    gauss  = apply_gaussian(img)
    med    = apply_median(img)
    sobel  = apply_sobel(img)
    prew   = apply_prewitt(img)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    fig.suptitle(f"Spatial Filters – {name}", fontsize=13, fontweight="bold")
    data = [("Original", img), ("Gaussian Blur", gauss),
            ("Median Filter", med), ("Sobel Edge", sobel),
            ("Prewitt Edge", prew)]
    for ax, (title, d) in zip(axes, data):
        ax.imshow(d, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    return save_fig(fig, f"{name}_spatial_filters.png")

def plot_fft(img, name):
    lp, mag_before, mag_after = fft_lowpass(img, cutoff=30)
    hp = fft_highpass(img, cutoff=15)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(f"Frequency Domain Analysis – {name}", fontsize=13, fontweight="bold")

    axes[0, 0].imshow(img,        cmap="gray"); axes[0, 0].set_title("Original")
    axes[0, 1].imshow(mag_before, cmap="inferno"); axes[0, 1].set_title("FFT Spectrum (before)")
    axes[0, 2].imshow(mag_after,  cmap="inferno"); axes[0, 2].set_title("FFT Spectrum (after LP)")
    axes[1, 0].imshow(lp,         cmap="gray"); axes[1, 0].set_title("Low-Pass (denoised)")
    axes[1, 1].imshow(hp,         cmap="gray"); axes[1, 1].set_title("High-Pass (edges/detail)")

    # frequency magnitude profile (horizontal centre line)
    mid = mag_before.shape[0] // 2
    axes[1, 2].plot(mag_before[mid], label="Before LP", alpha=0.8)
    axes[1, 2].plot(mag_after[mid],  label="After LP",  alpha=0.8)
    axes[1, 2].set_title("Magnitude Profile (centre row)")
    axes[1, 2].legend(fontsize=8)
    axes[1, 2].set_xlabel("Frequency bin")
    axes[1, 2].set_ylabel("log|F|")

    for row in axes[:2, :2]:
        for ax in row:
            ax.axis("off")
    plt.tight_layout()
    return save_fig(fig, f"{name}_fft_analysis.png")

def plot_morphology(img, name):
    seg = segment_otsu(img)
    binary_rock = (seg == 3).astype(np.uint8)
    ops = morph_demo(binary_rock, radius=3)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    fig.suptitle(f"Morphological Operations (Big-Rock class) – {name}",
                 fontsize=12, fontweight="bold")
    axes[0].imshow(binary_rock, cmap="gray"); axes[0].set_title("Binary Mask")
    for ax, (op_name, result) in zip(axes[1:], ops.items()):
        ax.imshow(result, cmap="gray")
        ax.set_title(op_name.capitalize())
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    return save_fig(fig, f"{name}_morphology.png")

def plot_segmentation(img, seg_raw, seg_clean, gt, name, iou_raw, iou_clean):
    has_gt = gt is not None

    ncols = 5 if has_gt else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 4))
    fig.suptitle(f"Segmentation Results – {name}", fontsize=12, fontweight="bold")

    axes[0].imshow(img, cmap="gray"); axes[0].set_title("Input Image"); axes[0].axis("off")
    axes[1].imshow(colorize_seg(seg_raw));   axes[1].set_title("Raw Segmentation");     axes[1].axis("off")
    axes[2].imshow(colorize_seg(seg_clean)); axes[2].set_title("Morpho-Cleaned Seg");   axes[2].axis("off")

    if has_gt:
        gt_vis = gt.copy()
        gt_vis[gt_vis < 0] = 0
        axes[3].imshow(colorize_seg(gt_vis)); axes[3].set_title("Ground Truth"); axes[3].axis("off")

        # IoU bar chart
        ax4 = axes[4]
        x = np.arange(NUM_CLASSES)
        w = 0.35
        bars_r = ax4.bar(x - w/2, [v if not np.isnan(v) else 0 for v in iou_raw],
                         w, label="Raw Seg", color="steelblue", alpha=0.8)
        bars_c = ax4.bar(x + w/2, [v if not np.isnan(v) else 0 for v in iou_clean],
                         w, label="Cleaned Seg", color="darkorange", alpha=0.8)
        ax4.set_xticks(x); ax4.set_xticklabels(CLASS_NAMES, rotation=15, fontsize=8)
        ax4.set_ylim(0, 1); ax4.set_ylabel("IoU")
        ax4.set_title("IoU per Class"); ax4.legend(fontsize=8)
        ax4.axhline(0.5, color="red", linewidth=0.8, linestyle="--", alpha=0.6)

    # legend
    patches = [mpatches.Patch(color=c, label=n)
               for c, n in zip(CLASS_COLORS, CLASS_NAMES)]
    fig.legend(handles=patches, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), fontsize=9)
    plt.tight_layout()
    return save_fig(fig, f"{name}_segmentation.png")

def plot_summary(results):
    """Bar chart comparing IoU/Accuracy across all images."""
    names    = [r["name"] for r in results if r.get("has_gt")]
    if not names:
        return None
    miou_raw   = [r["miou_raw"]   for r in results if r.get("has_gt")]
    miou_clean = [r["miou_clean"] for r in results if r.get("has_gt")]
    acc_raw    = [r["acc_raw"]    for r in results if r.get("has_gt")]
    acc_clean  = [r["acc_clean"]  for r in results if r.get("has_gt")]

    x = np.arange(len(names))
    w = 0.2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(10, len(names) * 2 + 2), 5))
    fig.suptitle("Summary: Raw vs Morpho-Cleaned Segmentation", fontsize=13, fontweight="bold")

    ax1.bar(x - w/2, miou_raw,   w, label="Raw",     color="steelblue",  alpha=0.85)
    ax1.bar(x + w/2, miou_clean, w, label="Cleaned",  color="darkorange", alpha=0.85)
    ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_ylim(0, 1); ax1.set_ylabel("Mean IoU")
    ax1.set_title("Mean IoU"); ax1.legend()

    ax2.bar(x - w/2, acc_raw,   w, label="Raw",    color="steelblue",  alpha=0.85)
    ax2.bar(x + w/2, acc_clean, w, label="Cleaned", color="darkorange", alpha=0.85)
    ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=20, ha="right")
    ax2.set_ylim(0, 1); ax2.set_ylabel("Pixel Accuracy")
    ax2.set_title("Pixel Accuracy"); ax2.legend()

    plt.tight_layout()
    return save_fig(fig, "summary_metrics.png")

# ─────────────────────────────────────────────
# 8. Main pipeline
# ─────────────────────────────────────────────

def run_pipeline(image_paths, mask_paths):
    all_results = []

    for idx, img_path in enumerate(image_paths):
        name = os.path.splitext(os.path.basename(img_path))[0]
        mask_path = mask_paths.get(name)

        print(f"\n[{idx+1}/{len(image_paths)}] Processing: {name}")
        print(f"  Image: {img_path}")
        print(f"  Mask : {mask_path or 'not found'}")

        try:
            img, gt = preprocess(img_path, mask_path)
        except Exception as e:
            print(f"  ERROR loading: {e}")
            continue

        # ── Spatial filters ──────────────────────────────
        print("  → Spatial filters …")
        sf_path = plot_spatial_filters(img, name)
        print(f"     saved: {sf_path}")

        # ── Frequency analysis ───────────────────────────
        print("  → FFT analysis …")
        fft_path = plot_fft(img, name)
        print(f"     saved: {fft_path}")

        # ── Morphology ───────────────────────────────────
        print("  → Morphological ops …")
        morph_path = plot_morphology(img, name)
        print(f"     saved: {morph_path}")

        # ── Segmentation ─────────────────────────────────
        print("  → Segmentation …")
        # also try on denoised (low-pass) image
        lp_img, _, _ = fft_lowpass(img, cutoff=30)
        seg_raw   = segment_otsu(img)
        seg_clean = segment_with_morph_cleanup(img)
        seg_lp    = segment_with_morph_cleanup(lp_img)

        result = {"name": name, "has_gt": gt is not None,
                  "iou_raw": [float("nan")] * NUM_CLASSES,
                  "iou_clean": [float("nan")] * NUM_CLASSES,
                  "miou_raw": float("nan"), "miou_clean": float("nan"),
                  "acc_raw": float("nan"), "acc_clean": float("nan")}

        if gt is not None:
            iou_raw,   miou_raw   = compute_iou(seg_raw,   gt)
            iou_clean, miou_clean = compute_iou(seg_clean, gt)
            acc_raw   = compute_accuracy(seg_raw,   gt)
            acc_clean = compute_accuracy(seg_clean, gt)

            result.update({"iou_raw": iou_raw, "iou_clean": iou_clean,
                           "miou_raw": miou_raw, "miou_clean": miou_clean,
                           "acc_raw": acc_raw,   "acc_clean": acc_clean})

            print(f"     mIoU  raw={miou_raw:.3f}  cleaned={miou_clean:.3f}")
            print(f"     Acc   raw={acc_raw:.3f}   cleaned={acc_clean:.3f}")
            for c, cn in enumerate(CLASS_NAMES):
                print(f"       {cn:10s}: IoU raw={iou_raw[c]:.3f}  "
                      f"cleaned={iou_clean[c]:.3f}")
        else:
            iou_raw   = [float("nan")] * NUM_CLASSES
            iou_clean = [float("nan")] * NUM_CLASSES

        seg_path = plot_segmentation(img, seg_raw, seg_clean, gt, name,
                                     iou_raw, iou_clean)
        print(f"     saved: {seg_path}")
        all_results.append(result)

    # ── Summary ───────────────────────────────────────
    print("\n── Summary ──────────────────────────────────")
    sum_path = plot_summary(all_results)
    if sum_path:
        print(f"  saved: {sum_path}")

    gt_results = [r for r in all_results if r["has_gt"]]
    if gt_results:
        avg_miou_raw   = np.nanmean([r["miou_raw"]   for r in gt_results])
        avg_miou_clean = np.nanmean([r["miou_clean"] for r in gt_results])
        avg_acc_raw    = np.nanmean([r["acc_raw"]    for r in gt_results])
        avg_acc_clean  = np.nanmean([r["acc_clean"]  for r in gt_results])
        print(f"  Avg mIoU  : raw={avg_miou_raw:.3f}  cleaned={avg_miou_clean:.3f}")
        print(f"  Avg Acc   : raw={avg_acc_raw:.3f}   cleaned={avg_acc_clean:.3f}")
    else:
        print("  No ground-truth masks found – skipping numeric summary.")

    print(f"\nAll outputs saved to: {os.path.abspath(OUT_DIR)}/")
    return all_results

# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Mars Terrain Pipeline")
    parser.add_argument("--demo",       action="store_true",
                        help="Generate synthetic demo data and run pipeline")
    parser.add_argument("--img_dir",   default="dataset",
                        help="Directory containing Mars rover images (supports recursive search)")
    parser.add_argument("--mask_dir",  default="data/masks",
                        help="Directory containing RGB-encoded masks (optional)")
    parser.add_argument("--max_imgs",  type=int, default=10,
                        help="Maximum number of images to process")
    args = parser.parse_args()

    if args.demo:
        print("Generating synthetic demo dataset …")
        make_demo_data(n=4)

    image_paths = sorted(glob.glob(os.path.join(args.img_dir, "**", "*.jpg"), recursive=True) +
                         glob.glob(os.path.join(args.img_dir, "**", "*.png"), recursive=True) +
                         glob.glob(os.path.join(args.img_dir, "**", "*.JPG"), recursive=True) +
                         glob.glob(os.path.join(args.img_dir, "**", "*.PNG"), recursive=True))
    image_paths = image_paths[:args.max_imgs]

    if not image_paths:
        print(f"No images found in '{args.img_dir}'.")
        print("Run with --demo to generate synthetic data, or set --img_dir.")
        return

    mask_paths = {}
    if os.path.isdir(args.mask_dir):
        for ext in ("*.png", "*.jpg"):
            for p in glob.glob(os.path.join(args.mask_dir, ext)):
                stem = os.path.splitext(os.path.basename(p))[0]
                mask_paths[stem] = p

    print(f"\nFound {len(image_paths)} image(s), {len(mask_paths)} mask(s).")
    run_pipeline(image_paths, mask_paths)

if __name__ == "__main__":
    main()
