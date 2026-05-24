#!/usr/bin/env python3
"""
PCB Defect Detection & Classification System
=============================================
Based on: Chaudhary, Dave, Upla — S.V. National Institute of Technology, Surat
"Automatic Visual Inspection of Printed Circuit Board for Defect Detection
and Classification"

Usage:
    pip install flask opencv-python-headless numpy scipy scikit-image Pillow
    python pcb_inspector.py
    # then open http://localhost:5050
"""

# ══════════════════════════════════════════════════════════════════════════════
#  IMPORTS
# ══════════════════════════════════════════════════════════════════════════════

import base64
import os
import threading
import time
import traceback
import webbrowser

import cv2
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image                       # noqa: F401  (kept for completeness)
from scipy import ndimage
from skimage import measure

# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def load_image(data: bytes) -> np.ndarray:
    """Decode image bytes → BGR numpy array."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image — unsupported format or corrupt file.")
    return img


def encode_image(img_bgr: np.ndarray) -> str:
    """BGR numpy array → base64 PNG data-URI string."""
    _, buf = cv2.imencode(".png", img_bgr)
    b64 = base64.b64encode(buf).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def grey_to_bgr(grey: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def binary_to_bgr(binary: np.ndarray) -> np.ndarray:
    """Convert 0/1 binary image to displayable BGR."""
    return cv2.cvtColor((binary * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 1 — IMAGE REGISTRATION  (Section II)
# ══════════════════════════════════════════════════════════════════════════════

def to_grey(img: np.ndarray) -> np.ndarray:
    """
    Equation (1): Greylevel = 0.299·R + 0.587·G + 0.114·B
    OpenCV stores channels as BGR, so R = ch2, G = ch1, B = ch0.
    """
    if img.ndim == 2:
        return img
    return (
        0.299 * img[:, :, 2] +
        0.587 * img[:, :, 1] +
        0.114 * img[:, :, 0]
    ).astype(np.uint8)


def register_images(
    template_bgr: np.ndarray,
    test_bgr: np.ndarray,
) -> tuple[np.ndarray, float]:
    """
    Align the test image to the template coordinate space.

    Paper uses FAST feature extraction + SSD matching + MSAC homography.
    Implementation uses ORB (FAST + BRIEF descriptors) with BFMatcher
    (Hamming distance — equivalent to SSD on binary descriptors) and
    cv2.findHomography with RANSAC.

    Returns (registered_bgr, elapsed_seconds).
    """
    t0 = time.time()

    h, w = template_bgr.shape[:2]

    # Resize test to template dimensions before feature extraction
    if test_bgr.shape[:2] != (h, w):
        test_bgr = cv2.resize(test_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    g_tmpl = to_grey(template_bgr)
    g_test = to_grey(test_bgr)

    # ORB detector — 2000 features, FAST threshold 10
    orb = cv2.ORB_create(nfeatures=2000, fastThreshold=10)
    kp1, des1 = orb.detectAndCompute(g_tmpl, None)
    kp2, des2 = orb.detectAndCompute(g_test, None)

    registered = test_bgr.copy()   # fallback: return as-is if matching fails

    if (des1 is not None and des2 is not None
            and len(kp1) >= 4 and len(kp2) >= 4):
        try:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)
            good = matches[:min(200, len(matches))]

            if len(good) >= 4:
                src_pts = np.float32(
                    [kp1[m.queryIdx].pt for m in good]
                ).reshape(-1, 1, 2)
                dst_pts = np.float32(
                    [kp2[m.trainIdx].pt for m in good]
                ).reshape(-1, 1, 2)
                M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
                if M is not None:
                    registered = cv2.warpPerspective(test_bgr, M, (w, h))
        except Exception:
            pass   # silently fall back to unregistered image

    return registered, round(time.time() - t0, 3)


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 2 — PRE-PROCESSING  (Section III)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(
    img_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Three-step pre-processing pipeline (applied identically to both images):
      1. Greyscale conversion — Equation (1)
      2. Median filter 7×7   — removes salt-and-pepper noise
      3. Gaussian LP σ=1     — suppresses intensity variation at edges
                               to prevent improper binarisation

    Returns (gaussian_filtered, grey, median_filtered, elapsed_seconds).
    """
    t0 = time.time()
    grey   = to_grey(img_bgr)
    median = cv2.medianBlur(grey, 7)
    gauss  = cv2.GaussianBlur(median, (0, 0), sigmaX=1, sigmaY=1)
    return gauss, grey, median, round(time.time() - t0, 3)


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 3 — IMAGE SEGMENTATION  (Section IV)
# ══════════════════════════════════════════════════════════════════════════════

def segment_pcb(
    gauss: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Histogram thresholding → three binary masks.

    Equation (2): Wiring tracks  =  1  if 95 < G < 140,  else 0
    Equation (3): Soldering pads =  1  if G > 140,        else 0
                  Holes          =  zero-regions inside soldering pads
                                    (region-fill sp, subtract sp)

    A morphological close (3×3 ellipse, 1 iteration) cleans boundary noise.
    Returns (wiring_tracks, soldering_pads, holes) — all binary uint8.
    """
    # Threshold
    wt  = np.where((gauss > 95)  & (gauss < 140), 1, 0).astype(np.uint8)
    sp  = np.where(gauss > 140, 1, 0).astype(np.uint8)

    # Morphological close
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    wt = cv2.morphologyEx(wt, cv2.MORPH_CLOSE, kernel, iterations=1)
    sp = cv2.morphologyEx(sp, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Holes = filled(sp) − sp
    sp_filled = ndimage.binary_fill_holes(sp).astype(np.uint8)
    holes = np.clip(sp_filled - sp, 0, 1).astype(np.uint8)

    return wt, sp, holes


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 4 — DEFECT DETECTION  (Section V)
# ══════════════════════════════════════════════════════════════════════════════

MIN_DEFECT_AREA = 50   # pixels — area filter threshold


def area_filter(binary: np.ndarray, min_area: int = MIN_DEFECT_AREA) -> np.ndarray:
    """Remove connected components smaller than min_area pixels."""
    labeled = measure.label(binary, connectivity=2)
    out = np.zeros_like(binary)
    for region in measure.regionprops(labeled):
        if region.area >= min_area:
            out[labeled == region.label] = 1
    return out


def detect_defects(
    test_seg: np.ndarray,
    tmpl_seg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Equations (4) & (5):
        PD_i = testing_i  − template_i   (extra material)
        ND_i = template_i − testing_i    (missing material)

    Both outputs are area-filtered to remove edge-binarisation artefacts.
    Called independently for each segmentation layer (wiring, pads, holes).
    """
    pd = np.clip(
        test_seg.astype(np.int16) - tmpl_seg.astype(np.int16), 0, 1
    ).astype(np.uint8)
    nd = np.clip(
        tmpl_seg.astype(np.int16) - test_seg.astype(np.int16), 0, 1
    ).astype(np.uint8)
    return area_filter(pd), area_filter(nd)


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 5 — DEFECT CLASSIFICATION  (Section VI)
# ══════════════════════════════════════════════════════════════════════════════

# ── Shared crop helper ──────────────────────────────────────────────────────

def _neighbourhood_crop(
    binary: np.ndarray,
    centroid: tuple[int, int],
    max_r: int,
) -> np.ndarray:
    """Crop a square neighbourhood of side 2·max_r around centroid."""
    r, c = centroid
    r0 = max(0, r - max_r);  r1 = min(binary.shape[0], r + max_r)
    c0 = max(0, c - max_r);  c1 = min(binary.shape[1], c + max_r)
    return binary[r0:r1, c0:c1]


def _region_radius(region) -> int:
    """Half the larger bounding-box dimension, plus a 1-pixel margin."""
    return max(
        region.bbox[2] - region.bbox[0],
        region.bbox[3] - region.bbox[1],
    ) // 2 + 1


# ── A: Wiring tracks — positive defects (Figure 10) ─────────────────────────

def classify_wiring_positive(
    pd_wt: np.ndarray,
    sp_tmpl: np.ndarray,
) -> list[dict]:
    """
    Figure 10 decision tree.
    For each blob in pd_wt, count connected components N in a WT neighbourhood:

        N = 0  →  Spurious Copper
        N = 1  →  crop soldering pad empty?
                    Yes → Excessive Short
                    No  → Spur
        N = 2  →  Short
        N > 2  →  Conductor Too Close
    """
    defects = []
    labeled = measure.label(pd_wt, connectivity=2)

    for region in measure.regionprops(labeled):
        r, c   = int(region.centroid[0]), int(region.centroid[1])
        max_r  = _region_radius(region)
        crop   = _neighbourhood_crop(pd_wt, (r, c), max_r)
        N      = len(np.unique(measure.label(crop, connectivity=2))) - 1

        if N == 0:
            defect_type = "Spurious Copper"
        elif N == 1:
            crop_sp = _neighbourhood_crop(sp_tmpl, (r, c), max_r)
            defect_type = "Excessive Short" if crop_sp.sum() == 0 else "Spur"
        elif N == 2:
            defect_type = "Short"
        else:
            defect_type = "Conductor Too Close"

        defects.append(_make_defect(defect_type, "positive", "wiring_tracks", region))

    return defects


# ── B: Wiring tracks — negative defects (Figure 11) ─────────────────────────

def classify_wiring_negative(
    nd_wt: np.ndarray,
    sp_tmpl: np.ndarray,
    wt_test: np.ndarray,
) -> list[dict]:
    """
    Figure 11 decision tree.

        N > 2  →  Conductor Too Close
        N = 1  →  all pixels = 1?
                    Yes → Pinhole
                  crop SP empty?
                    Yes → Missing Conductor
                  count N1 in test WT crop:
                    N1 = 1 → Mouse Bite
                    N1 = 2 → Open Circuit
    """
    defects = []
    labeled = measure.label(nd_wt, connectivity=2)

    for region in measure.regionprops(labeled):
        r, c  = int(region.centroid[0]), int(region.centroid[1])
        max_r = _region_radius(region)
        crop  = _neighbourhood_crop(nd_wt, (r, c), max_r)
        N     = len(np.unique(measure.label(crop, connectivity=2))) - 1

        if N > 2:
            defect_type = "Conductor Too Close"
        elif N == 1 and crop.sum() == crop.size:
            defect_type = "Pinhole"
        else:
            crop_sp = _neighbourhood_crop(sp_tmpl, (r, c), max_r)
            if crop_sp.sum() == 0:
                defect_type = "Missing Conductor"
            else:
                crop_wt1 = _neighbourhood_crop(wt_test, (r, c), max_r)
                N1 = len(np.unique(measure.label(crop_wt1, connectivity=2))) - 1
                defect_type = "Mouse Bite" if N1 == 1 else "Open Circuit"

        defects.append(_make_defect(defect_type, "negative", "wiring_tracks", region))

    return defects


# ── C: Soldering pads (Figure 12) ────────────────────────────────────────────

def classify_soldering_positive(pd_sp: np.ndarray) -> list[dict]:
    """
    Area > 1200 px → Under Etch   (etching defect, large blob)
    Area ≤ 1200 px → Spur         (localised, small blob)
    """
    defects = []
    for region in measure.regionprops(measure.label(pd_sp, connectivity=2)):
        dtype = "Under Etch" if region.area > 1200 else "Spur"
        defects.append(_make_defect(dtype, "positive", "soldering_pads", region))
    return defects


def classify_soldering_negative(nd_sp: np.ndarray) -> list[dict]:
    """
    Area > 1200 px → Over Etch    (etching defect, large blob)
    Area ≤ 1200 px → Mouse Bite   (localised, small blob)
    """
    defects = []
    for region in measure.regionprops(measure.label(nd_sp, connectivity=2)):
        dtype = "Over Etch" if region.area > 1200 else "Mouse Bite"
        defects.append(_make_defect(dtype, "negative", "soldering_pads", region))
    return defects


# ── D: Holes — Hu's 2nd invariant moment (Section VI-C) ─────────────────────

def _hu2_moment(binary_patch: np.ndarray) -> float:
    """
    Compute Hu's 2nd invariant moment for shape classification.
    Paper values: circle ≈ 3×10⁻⁵, ring ≈ 40×10⁻⁵, half-moon ≈ 6390×10⁻⁵.
    Using |hu[1]| makes the value always positive regardless of sign convention.
    """
    m  = cv2.moments((binary_patch * 255).astype(np.uint8))
    hu = cv2.HuMoments(m)
    return float(abs(hu[1]))


def _classify_hole_shape(binary_patch: np.ndarray, polarity: str) -> str:
    """
    Thresholds chosen to separate the paper's reported moment values:
        < 20×10⁻⁵  → circle   → Pinhole          / Missing Hole
        20–3000     → ring     → Wrong Size (Big)  / Wrong Size (Small)
        > 3000      → half-moon→ Breakout           / Breakout
    """
    hu2 = _hu2_moment(binary_patch)
    if hu2 < 20e-5:
        shape = "circle"
    elif hu2 < 3000e-5:
        shape = "ring"
    else:
        shape = "half-moon"

    mapping = {
        "positive": {
            "circle":    "Pinhole",
            "ring":      "Wrong Size Hole (Big)",
            "half-moon": "Breakout",
        },
        "negative": {
            "circle":    "Missing Hole",
            "ring":      "Wrong Size Hole (Small)",
            "half-moon": "Breakout",
        },
    }
    return mapping[polarity][shape]


def classify_holes(
    pd_holes: np.ndarray,
    nd_holes: np.ndarray,
) -> list[dict]:
    defects = []
    for binary, polarity in [(pd_holes, "positive"), (nd_holes, "negative")]:
        for region in measure.regionprops(measure.label(binary, connectivity=2)):
            r0, c0, r1, c1 = region.bbox
            patch      = binary[r0:r1, c0:c1]
            dtype      = _classify_hole_shape(patch, polarity)
            defects.append(_make_defect(dtype, polarity, "holes", region))
    return defects


# ── Shared defect dict builder ────────────────────────────────────────────────

def _make_defect(
    defect_type: str,
    polarity: str,
    region: str,
    skimage_region,
) -> dict:
    return {
        "type":     defect_type,
        "polarity": polarity,
        "region":   region,
        "bbox":     list(skimage_region.bbox),         # [r0, c0, r1, c1]
        "centroid": [int(skimage_region.centroid[0]),
                     int(skimage_region.centroid[1])],
        "area":     int(skimage_region.area),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  RESULT VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

_COLOUR = {
    "positive": (50,  140, 255),   # orange-blue  BGR
    "negative": (220,  60,  30),   # red-blue     BGR
}
_LABEL_BG = {
    "positive": (30,  110, 220),
    "negative": (180,  40,  20),
}


def draw_annotated_result(base_bgr: np.ndarray, defects: list[dict]) -> np.ndarray:
    """Draw labelled bounding boxes on the test image."""
    out = base_bgr.copy()
    for d in defects:
        r0, c0, r1, c1 = d["bbox"]
        col   = _COLOUR[d["polarity"]]
        bg    = _LABEL_BG[d["polarity"]]
        label = d["type"]
        cv2.rectangle(out, (c0, r0), (c1, r1), col, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(out, (c0, r0 - th - 6), (c0 + tw + 4, r0), bg, -1)
        cv2.putText(out, label, (c0 + 2, r0 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out


def draw_diff_overlay(
    base_bgr: np.ndarray,
    pd_wt: np.ndarray, nd_wt: np.ndarray,
    pd_sp: np.ndarray, nd_sp: np.ndarray,
    pd_h:  np.ndarray, nd_h:  np.ndarray,
) -> np.ndarray:
    """Colour-coded difference overlay: orange = positive, red = negative."""
    out = base_bgr.copy()
    pd_all = np.clip(pd_wt.astype(int) + pd_sp + pd_h, 0, 1).astype(bool)
    nd_all = np.clip(nd_wt.astype(int) + nd_sp + nd_h, 0, 1).astype(bool)
    out[pd_all] = (50,  140, 255)
    out[nd_all] = (220,  60,  30)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE  — inspect_pcb()
# ══════════════════════════════════════════════════════════════════════════════

def inspect_pcb(template_bytes: bytes, test_bytes: bytes) -> dict:
    """
    Full 5-stage inspection pipeline.

    Parameters
    ----------
    template_bytes : bytes
        Raw bytes of the reference (defect-free) PCB image.
    test_bytes : bytes
        Raw bytes of the board under inspection.

    Returns
    -------
    dict with keys:
        timing        – per-stage elapsed seconds + total
        defect_count  – int
        defects       – list of defect dicts
        images        – dict of base64 PNG data-URIs for every intermediate
    """
    timing = {}

    # Load ────────────────────────────────────────────────────────────────────
    tmpl_bgr = load_image(template_bytes)
    test_bgr = load_image(test_bytes)
    h, w = tmpl_bgr.shape[:2]
    test_bgr = cv2.resize(test_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    # Stage 1 — Registration ──────────────────────────────────────────────────
    registered, timing["registration"] = register_images(tmpl_bgr, test_bgr)

    # Stage 2 — Pre-processing ────────────────────────────────────────────────
    t0 = time.time()
    gauss_tmpl, grey_tmpl, med_tmpl, _ = preprocess(tmpl_bgr)
    gauss_test, grey_test, med_test, _ = preprocess(registered)
    timing["preprocessing"] = round(time.time() - t0, 3)

    # Stage 3 — Segmentation ──────────────────────────────────────────────────
    t0 = time.time()
    wt_tmpl, sp_tmpl, h_tmpl = segment_pcb(gauss_tmpl)
    wt_test, sp_test, h_test = segment_pcb(gauss_test)
    timing["segmentation"] = round(time.time() - t0, 3)

    # Stage 4 — Detection ─────────────────────────────────────────────────────
    t0 = time.time()
    pd_wt, nd_wt = detect_defects(wt_test, wt_tmpl)
    pd_sp, nd_sp = detect_defects(sp_test, sp_tmpl)
    pd_h,  nd_h  = detect_defects(h_test,  h_tmpl)
    timing["detection"] = round(time.time() - t0, 3)

    # Stage 5 — Classification ────────────────────────────────────────────────
    t0 = time.time()
    defects = (
        classify_wiring_positive(pd_wt, sp_tmpl) +
        classify_wiring_negative(nd_wt, sp_tmpl, wt_test) +
        classify_soldering_positive(pd_sp) +
        classify_soldering_negative(nd_sp) +
        classify_holes(pd_h, nd_h)
    )
    timing["classification"] = round(time.time() - t0, 3)
    timing["total"] = round(sum(timing.values()), 3)

    # Visualisation ───────────────────────────────────────────────────────────
    result_img  = draw_annotated_result(registered, defects)
    overlay_img = draw_diff_overlay(
        registered, pd_wt, nd_wt, pd_sp, nd_sp, pd_h, nd_h
    )

    images = {
        "template":        encode_image(tmpl_bgr),
        "registered":      encode_image(registered),
        "grey_scale":      encode_image(grey_to_bgr(grey_test)),
        "median_filtered": encode_image(grey_to_bgr(med_test)),
        "gauss_filtered":  encode_image(grey_to_bgr(gauss_test)),
        "seg_wiring":      encode_image(binary_to_bgr(wt_test)),
        "seg_soldering":   encode_image(binary_to_bgr(sp_test)),
        "seg_holes":       encode_image(binary_to_bgr(h_test)),
        "pd_wiring":       encode_image(binary_to_bgr(pd_wt)),
        "nd_wiring":       encode_image(binary_to_bgr(nd_wt)),
        "pd_soldering":    encode_image(binary_to_bgr(pd_sp)),
        "nd_soldering":    encode_image(binary_to_bgr(nd_sp)),
        "overlay":         encode_image(overlay_img),
        "result":          encode_image(result_img),
    }

    return {
        "timing":       timing,
        "defect_count": len(defects),
        "defects":      defects,
        "images":       images,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  FLASK SERVER
# ══════════════════════════════════════════════════════════════════════════════

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB per upload


@app.route("/")
def index():
    return _HTML


@app.route("/inspect", methods=["POST"])
def inspect():
    """
    POST /inspect
    Form fields: template (file), test (file)
    Returns:     JSON — see inspect_pcb() docstring
    """
    try:
        template_file = request.files.get("template")
        test_file     = request.files.get("test")

        if not template_file or not test_file:
            return jsonify({"error": "Both 'template' and 'test' image files are required."}), 400

        result = inspect_pcb(template_file.read(), test_file.read())
        return jsonify(result)

    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


# ══════════════════════════════════════════════════════════════════════════════
#  EMBEDDED HTML FRONTEND
# ══════════════════════════════════════════════════════════════════════════════

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>PCB Inspector</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;400;600;700&family=Barlow+Condensed:wght@400;600;700&display=swap" rel="stylesheet"/>
<style>
:root{
  --bg:#090c0e;--panel:#0d1215;--surface:#121920;--border:#1b2a35;
  --accent:#00c8ff;--accent2:#ff6b35;
  --pos:#ff8c42;--neg:#3d9cff;
  --ok:#22d3a0;--warn:#f5c842;
  --text:#c5d5e0;--muted:#3d5568;
  --mono:'Share Tech Mono',monospace;
  --sans:'Barlow',sans-serif;
  --cond:'Barlow Condensed',sans-serif;
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:var(--sans);font-size:14px;min-height:100vh;overflow-x:hidden}
body::before{content:'';position:fixed;inset:0;background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,.05) 2px,rgba(0,0,0,.05) 4px);pointer-events:none;z-index:9999}

/* ── Header ── */
header{display:flex;align-items:center;justify-content:space-between;padding:0 28px;height:52px;background:var(--panel);border-bottom:1px solid var(--border);position:sticky;top:0;z-index:100}
.logo{display:flex;align-items:center;gap:12px}
.logo-hex{width:30px;height:30px;background:var(--accent);clip-path:polygon(50% 0%,100% 25%,100% 75%,50% 100%,0% 75%,0% 25%);animation:hpulse 3s ease-in-out infinite}
@keyframes hpulse{0%,100%{opacity:1}50%{opacity:.7}}
.logo-name{font-family:var(--cond);font-size:19px;font-weight:700;letter-spacing:2px;color:#fff}
.logo-sub{font-family:var(--mono);font-size:9px;color:var(--muted);letter-spacing:3px}
.hdr-status{font-family:var(--mono);font-size:10px;color:var(--muted);display:flex;align-items:center;gap:7px}
.sdot{width:7px;height:7px;border-radius:50%;background:var(--ok);animation:blink 2s step-end infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.25}}

/* ── Layout ── */
main{display:grid;grid-template-columns:320px 1fr;min-height:calc(100vh - 52px)}
aside{background:var(--panel);border-right:1px solid var(--border);padding:20px;display:flex;flex-direction:column;gap:18px;overflow-y:auto}
.content{padding:22px;overflow-y:auto;display:flex;flex-direction:column;gap:20px}

/* ── Labels ── */
.sec-label{font-family:var(--mono);font-size:9px;color:var(--accent);letter-spacing:3px;text-transform:uppercase;border-bottom:1px solid var(--border);padding-bottom:7px;margin-bottom:10px}

/* ── Upload zones ── */
.upload-zone{border:1px dashed var(--border);border-radius:4px;padding:14px;cursor:pointer;transition:border-color .2s,background .2s;position:relative;text-align:center;min-height:90px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:5px}
.upload-zone:hover,.upload-zone.drag{border-color:var(--accent);background:rgba(0,200,255,.04)}
.upload-zone input[type=file]{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.upload-icon{font-size:22px;color:var(--muted);transition:color .2s}
.upload-zone:hover .upload-icon{color:var(--accent)}
.upload-title{font-family:var(--cond);font-size:13px;font-weight:700;color:var(--text);letter-spacing:1px}
.upload-hint{font-size:11px;color:var(--muted)}
.preview-wrap{position:relative;margin-top:7px;border-radius:4px;overflow:hidden;border:1px solid var(--border);display:none}
.preview-wrap img{width:100%;display:block;max-height:110px;object-fit:cover}
.preview-badge{position:absolute;bottom:4px;right:4px;background:rgba(0,0,0,.72);font-family:var(--mono);font-size:8px;color:var(--accent);padding:2px 5px;border-radius:2px;letter-spacing:1px}

/* ── Button ── */
.run-btn{width:100%;padding:13px;background:linear-gradient(135deg,var(--accent),#007bb8);border:none;border-radius:4px;font-family:var(--cond);font-size:15px;font-weight:700;letter-spacing:3px;color:#000;cursor:pointer;transition:opacity .2s,box-shadow .2s,transform .1s;text-transform:uppercase;position:relative;overflow:hidden}
.run-btn:disabled{opacity:.38;cursor:not-allowed}
.run-btn:not(:disabled):hover{opacity:.88;box-shadow:0 0 28px rgba(0,200,255,.38)}
.run-btn:not(:disabled):active{transform:scale(.98)}
.run-btn::after{content:'';position:absolute;top:-50%;left:-60%;width:40%;height:200%;background:rgba(255,255,255,.18);transform:skewX(-20deg);transition:left .4s}
.run-btn:not(:disabled):hover::after{left:120%}

/* ── Progress ── */
.prog-wrap{display:none}
.prog-wrap.on{display:block}
.prog-outer{background:var(--surface);border-radius:2px;height:2px;margin-top:7px;overflow:hidden}
.prog-inner{height:100%;width:0%;background:var(--accent);transition:width .35s;box-shadow:0 0 6px var(--accent)}
.prog-label{font-family:var(--mono);font-size:9px;color:var(--muted);margin-top:5px}

/* ── Alert ── */
.alert{padding:10px 14px;border-radius:4px;font-family:var(--mono);font-size:11px;display:none}
.alert.on{display:block}
.alert-err{background:rgba(255,50,50,.09);border:1px solid rgba(255,50,50,.28);color:#ff6060}
.alert-ok{background:rgba(34,211,160,.09);border:1px solid rgba(34,211,160,.28);color:var(--ok)}

/* ── Stats ── */
.stats-grid{display:grid;grid-template-columns:1fr 1fr;gap:7px}
.stat-card{background:var(--surface);border:1px solid var(--border);border-radius:4px;padding:9px 11px}
.stat-val{font-family:var(--mono);font-size:20px;font-weight:bold;color:var(--accent);line-height:1}
.stat-lbl{font-size:9px;color:var(--muted);margin-top:3px;letter-spacing:1px;text-transform:uppercase}
.timing-tbl{width:100%;border-collapse:collapse}
.timing-tbl td{font-family:var(--mono);font-size:11px;padding:3px 0;border-bottom:1px solid var(--border);color:var(--text)}
.timing-tbl td:last-child{text-align:right;color:var(--accent)}

/* ── Defect list ── */
.defect-list{display:flex;flex-direction:column;gap:3px;max-height:280px;overflow-y:auto}
.defect-list::-webkit-scrollbar{width:3px}
.defect-list::-webkit-scrollbar-thumb{background:var(--border)}
.defect-item{display:flex;align-items:center;gap:7px;background:var(--surface);border:1px solid var(--border);border-radius:4px;padding:7px 9px;cursor:default}
.defect-item:hover{border-color:var(--accent)}
.defect-dot{width:7px;height:7px;border-radius:50%;flex-shrink:0}
.defect-dot.positive{background:var(--pos)}
.defect-dot.negative{background:var(--neg)}
.defect-name{font-family:var(--cond);font-weight:600;font-size:13px;flex:1}
.defect-region{font-size:9px;color:var(--muted)}
.defect-area{font-family:var(--mono);font-size:9px;color:var(--muted)}

/* ── Tabs ── */
.tab-nav{display:flex;border-bottom:1px solid var(--border)}
.tab-btn{background:none;border:none;border-bottom:2px solid transparent;font-family:var(--cond);font-size:12px;font-weight:600;letter-spacing:2px;color:var(--muted);padding:9px 16px;cursor:pointer;text-transform:uppercase;transition:color .15s,border-color .15s;margin-bottom:-1px}
.tab-btn:hover{color:var(--text)}
.tab-btn.active{color:var(--accent);border-bottom-color:var(--accent)}
.tab-pane{display:none}
.tab-pane.active{display:block}

/* ── Image grid ── */
.img-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}
.img-card{background:var(--surface);border:1px solid var(--border);border-radius:4px;overflow:hidden;transition:border-color .15s,transform .15s}
.img-card:hover{border-color:var(--accent);transform:translateY(-2px)}
.img-card-hdr{padding:7px 11px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border)}
.img-card-title{font-family:var(--mono);font-size:9px;color:var(--accent);letter-spacing:2px;text-transform:uppercase}
.badge{font-family:var(--mono);font-size:8px;padding:2px 5px;border-radius:2px;letter-spacing:1px}
.badge-pos{background:rgba(255,140,66,.14);color:var(--pos)}
.badge-neg{background:rgba(61,156,255,.14);color:var(--neg)}
.badge-inf{background:rgba(0,200,255,.1);color:var(--accent)}
.img-card img{width:100%;display:block}

/* ── Result hero ── */
.result-hero{background:var(--surface);border:1px solid var(--accent);border-radius:4px;overflow:hidden;box-shadow:0 0 18px rgba(0,200,255,.12)}
.result-hero img{width:100%;display:block}
.result-hdr{padding:11px 15px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);background:rgba(0,200,255,.04)}
.result-title{font-family:var(--cond);font-size:15px;font-weight:700;letter-spacing:2px;text-transform:uppercase}
.cnt-badge{font-family:var(--mono);font-size:13px;background:rgba(0,200,255,.1);border:1px solid var(--accent);color:var(--accent);padding:3px 11px;border-radius:2px}
.legend{display:flex;gap:18px;padding:9px 15px;border-top:1px solid var(--border);flex-wrap:wrap}
.leg-item{display:flex;align-items:center;gap:5px;font-size:10px;color:var(--muted)}
.leg-sw{width:11px;height:11px;border-radius:2px}

/* ── Empty state ── */
.empty{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;padding:70px 30px;text-align:center;border:1px dashed var(--border);border-radius:4px;color:var(--muted)}
.empty-title{font-family:var(--cond);font-size:17px;font-weight:700;letter-spacing:2px;text-transform:uppercase}
.empty-sub{font-size:12px;max-width:280px;line-height:1.65}

/* ── Responsive ── */
@media(max-width:860px){main{grid-template-columns:1fr}aside{border-right:none;border-bottom:1px solid var(--border)}}
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:var(--panel)}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}
@keyframes fadeIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
.fade{animation:fadeIn .3s ease forwards}
</style>
</head>
<body>

<header>
  <div class="logo">
    <div class="logo-hex"></div>
    <div>
      <div class="logo-name">PCB INSPECTOR</div>
      <div class="logo-sub">Defect Detection &amp; Classification</div>
    </div>
  </div>
  <div class="hdr-status"><div class="sdot"></div>SYSTEM ONLINE</div>
</header>

<main>
<!-- ── Sidebar ────────────────────────────────────────────── -->
<aside>

  <div>
    <div class="sec-label">01 — Template image</div>
    <div class="upload-zone" id="zone-template"
         ondragover="drag(event,'template')"
         ondragleave="undrag(event,'template')"
         ondrop="drop(event,'template')">
      <input type="file" id="in-template" accept="image/*"
             onchange="setFile(event,'template')"/>
      <div class="upload-icon">⬡</div>
      <div class="upload-title">Reference PCB</div>
      <div class="upload-hint">Defect-free board</div>
    </div>
    <div class="preview-wrap" id="pw-template">
      <img id="prev-template" src="" alt="Template preview"/>
      <div class="preview-badge">TEMPLATE</div>
    </div>
  </div>

  <div>
    <div class="sec-label">02 — Test image</div>
    <div class="upload-zone" id="zone-test"
         ondragover="drag(event,'test')"
         ondragleave="undrag(event,'test')"
         ondrop="drop(event,'test')">
      <input type="file" id="in-test" accept="image/*"
             onchange="setFile(event,'test')"/>
      <div class="upload-icon">⬡</div>
      <div class="upload-title">Inspection PCB</div>
      <div class="upload-hint">Board under inspection</div>
    </div>
    <div class="preview-wrap" id="pw-test">
      <img id="prev-test" src="" alt="Test preview"/>
      <div class="preview-badge">TEST</div>
    </div>
  </div>

  <div>
    <button class="run-btn" id="run-btn" onclick="runInspection()" disabled>
      ▶ &nbsp;Run Inspection
    </button>
    <div class="prog-wrap" id="prog-wrap">
      <div class="prog-outer"><div class="prog-inner" id="prog-bar"></div></div>
      <div class="prog-label" id="prog-lbl">Initialising…</div>
    </div>
  </div>

  <div id="alert-box" class="alert"></div>

  <div id="sidebar-results" style="display:none">
    <div class="sec-label">03 — Summary</div>
    <div class="stats-grid">
      <div class="stat-card">
        <div class="stat-val" id="s-count">—</div>
        <div class="stat-lbl">Defects found</div>
      </div>
      <div class="stat-card">
        <div class="stat-val" id="s-time">—</div>
        <div class="stat-lbl">Total time (s)</div>
      </div>
      <div class="stat-card">
        <div class="stat-val" id="s-pos" style="color:var(--pos)">—</div>
        <div class="stat-lbl">Positive defects</div>
      </div>
      <div class="stat-card">
        <div class="stat-val" id="s-neg" style="color:var(--neg)">—</div>
        <div class="stat-lbl">Negative defects</div>
      </div>
    </div>

    <div class="sec-label" style="margin-top:14px">04 — Timing</div>
    <table class="timing-tbl" id="timing-tbl"></table>

    <div class="sec-label" style="margin-top:14px">05 — Defect list</div>
    <div class="defect-list" id="defect-list"></div>
  </div>

</aside>

<!-- ── Content ────────────────────────────────────────────── -->
<div class="content">

  <div class="empty" id="empty-state">
    <svg width="100" height="100" viewBox="0 0 100 100" fill="none" opacity=".25">
      <rect x="5" y="5" width="90" height="90" stroke="currentColor" stroke-width=".8"/>
      <circle cx="25" cy="25" r="6" stroke="currentColor" stroke-width="1.2"/>
      <circle cx="50" cy="25" r="6" stroke="currentColor" stroke-width="1.2"/>
      <circle cx="75" cy="25" r="6" stroke="currentColor" stroke-width="1.2"/>
      <circle cx="25" cy="50" r="6" stroke="currentColor" stroke-width="1.2"/>
      <circle cx="75" cy="50" r="6" stroke="currentColor" stroke-width="1.2"/>
      <circle cx="25" cy="75" r="6" stroke="currentColor" stroke-width="1.2"/>
      <circle cx="50" cy="75" r="6" stroke="currentColor" stroke-width="1.2"/>
      <circle cx="75" cy="75" r="6" stroke="currentColor" stroke-width="1.2"/>
      <line x1="31" y1="25" x2="44" y2="25" stroke="currentColor" stroke-width="1.2"/>
      <line x1="56" y1="25" x2="69" y2="25" stroke="currentColor" stroke-width="1.2"/>
      <line x1="25" y1="31" x2="25" y2="69" stroke="currentColor" stroke-width="1.2"/>
      <line x1="75" y1="31" x2="75" y2="69" stroke="currentColor" stroke-width="1.2"/>
      <line x1="50" y1="31" x2="50" y2="69" stroke="currentColor" stroke-width="1.2"/>
      <line x1="31" y1="50" x2="69" y2="50" stroke="currentColor" stroke-width="1.2"/>
      <line x1="31" y1="75" x2="44" y2="75" stroke="currentColor" stroke-width="1.2"/>
      <line x1="56" y1="75" x2="69" y2="75" stroke="currentColor" stroke-width="1.2"/>
    </svg>
    <div class="empty-title">Awaiting Inspection</div>
    <div class="empty-sub">Upload a template and a test PCB image, then click Run Inspection.</div>
  </div>

  <div id="results-area" style="display:none">

    <div class="tab-nav">
      <button class="tab-btn active" onclick="showTab('result')">Result</button>
      <button class="tab-btn" onclick="showTab('preprocessing')">Pre-processing</button>
      <button class="tab-btn" onclick="showTab('segmentation')">Segmentation</button>
      <button class="tab-btn" onclick="showTab('detection')">Detection</button>
    </div>

    <!-- Result tab -->
    <div id="tab-result" class="tab-pane active fade">
      <div class="result-hero" style="margin-top:14px">
        <div class="result-hdr">
          <div class="result-title">Final inspection result</div>
          <div class="cnt-badge" id="hero-count">0 DEFECTS</div>
        </div>
        <img id="result-img" src="" alt="Result"/>
        <div class="legend">
          <div class="leg-item">
            <div class="leg-sw" style="background:var(--pos)"></div>
            Positive — extra material
          </div>
          <div class="leg-item">
            <div class="leg-sw" style="background:var(--neg)"></div>
            Negative — missing material
          </div>
        </div>
      </div>
      <div class="img-grid" id="grid-compare" style="margin-top:12px"></div>
    </div>

    <!-- Pre-processing tab -->
    <div id="tab-preprocessing" class="tab-pane fade">
      <div class="img-grid" id="grid-preproc" style="margin-top:14px"></div>
    </div>

    <!-- Segmentation tab -->
    <div id="tab-segmentation" class="tab-pane fade">
      <div class="img-grid" id="grid-seg" style="margin-top:14px"></div>
    </div>

    <!-- Detection tab -->
    <div id="tab-detection" class="tab-pane fade">
      <div class="img-grid" id="grid-det" style="margin-top:14px"></div>
    </div>

  </div>
</div>
</main>

<script>
const files = {template: null, test: null};

function setFile(e, which) {
  const f = e.target.files[0]; if (!f) return; applyFile(which, f);
}
function drag(e, which) { e.preventDefault(); document.getElementById('zone-'+which).classList.add('drag'); }
function undrag(e, which) { document.getElementById('zone-'+which).classList.remove('drag'); }
function drop(e, which) {
  e.preventDefault(); undrag(e, which);
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith('image/')) applyFile(which, f);
}
function applyFile(which, f) {
  files[which] = f;
  const r = new FileReader();
  r.onload = ev => {
    document.getElementById('prev-'+which).src = ev.target.result;
    document.getElementById('pw-'+which).style.display = 'block';
  };
  r.readAsDataURL(f);
  document.getElementById('run-btn').disabled = !(files.template && files.test);
}

function showAlert(msg, type='err') {
  const el = document.getElementById('alert-box');
  el.textContent = msg;
  el.className = 'alert on alert-'+type;
  setTimeout(() => el.classList.remove('on'), 7000);
}

const STAGES = [
  [8,  'Loading images…'],
  [20, 'Registering images…'],
  [40, 'Pre-processing…'],
  [58, 'Segmenting PCB…'],
  [74, 'Detecting defects…'],
  [90, 'Classifying defects…'],
  [97, 'Building report…'],
];
let _stageIdx = 0, _stageTimer = null;

function startProgress() {
  document.getElementById('prog-wrap').classList.add('on');
  _stageIdx = 0;
  setProgress(0, 'Starting…');
  _stageTimer = setInterval(() => {
    if (_stageIdx < STAGES.length) {
      setProgress(STAGES[_stageIdx][0], STAGES[_stageIdx][1]);
      _stageIdx++;
    }
  }, 650);
}
function stopProgress() {
  clearInterval(_stageTimer);
  setProgress(100, 'Complete.');
  setTimeout(() => document.getElementById('prog-wrap').classList.remove('on'), 900);
}
function setProgress(pct, lbl) {
  document.getElementById('prog-bar').style.width = pct + '%';
  document.getElementById('prog-lbl').textContent = lbl;
}

async function runInspection() {
  const btn = document.getElementById('run-btn');
  btn.disabled = true;
  startProgress();
  document.getElementById('empty-state').style.display = 'flex';
  document.getElementById('results-area').style.display = 'none';

  try {
    const fd = new FormData();
    fd.append('template', files.template);
    fd.append('test',     files.test);
    const res  = await fetch('/inspect', {method:'POST', body:fd});
    const data = await res.json();
    if (data.error) { showAlert(data.error); return; }
    stopProgress();
    render(data);
    showAlert('Inspection complete — ' + data.defect_count + ' defect(s) found.', 'ok');
  } catch (err) {
    showAlert('Network error: ' + err.message);
    stopProgress();
  } finally {
    btn.disabled = false;
    btn.disabled = !(files.template && files.test);
  }
}

function render(data) {
  const {timing, defects, defect_count, images} = data;

  document.getElementById('empty-state').style.display   = 'none';
  document.getElementById('results-area').style.display  = 'block';
  document.getElementById('sidebar-results').style.display = 'block';

  // Summary stats
  const pos = defects.filter(d => d.polarity === 'positive').length;
  const neg = defects.filter(d => d.polarity === 'negative').length;
  document.getElementById('s-count').textContent = defect_count;
  document.getElementById('s-time').textContent  = timing.total;
  document.getElementById('s-pos').textContent   = pos;
  document.getElementById('s-neg').textContent   = neg;
  document.getElementById('hero-count').textContent =
    defect_count + ' DEFECT' + (defect_count !== 1 ? 'S' : '');

  // Timing table
  document.getElementById('timing-tbl').innerHTML =
    Object.entries(timing).map(([k, v]) =>
      `<tr><td>${k}</td><td>${v}s</td></tr>`
    ).join('');

  // Defect list
  document.getElementById('defect-list').innerHTML = defects.length === 0
    ? '<div style="text-align:center;color:var(--muted);font-size:11px;padding:10px">No defects detected</div>'
    : defects.map(d => `
        <div class="defect-item">
          <div class="defect-dot ${d.polarity}"></div>
          <div style="flex:1">
            <div class="defect-name">${d.type}</div>
            <div class="defect-region">${d.region.replace(/_/g,' ')}</div>
          </div>
          <div class="defect-area">${d.area}px</div>
        </div>`
    ).join('');

  // Result image
  document.getElementById('result-img').src = images.result;

  // Tab grids
  fill('grid-compare', [
    {title:'Template',        img:images.template,        badge:'REF',     cls:'badge-inf'},
    {title:'Registered test', img:images.registered,      badge:'ALIGNED', cls:'badge-inf'},
    {title:'Defect overlay',  img:images.overlay,         badge:'OVERLAY', cls:'badge-inf'},
  ]);
  fill('grid-preproc', [
    {title:'Grey scale',       img:images.grey_scale,      badge:'EQ.1',    cls:'badge-inf'},
    {title:'Median 7×7',       img:images.median_filtered, badge:'NOISE↓',  cls:'badge-inf'},
    {title:'Gaussian LP σ=1',  img:images.gauss_filtered,  badge:'SMOOTH',  cls:'badge-inf'},
  ]);
  fill('grid-seg', [
    {title:'Wiring tracks',    img:images.seg_wiring,      badge:'95<G<140',cls:'badge-inf'},
    {title:'Soldering pads',   img:images.seg_soldering,   badge:'G>140',   cls:'badge-inf'},
    {title:'Holes',            img:images.seg_holes,       badge:'FILLED',  cls:'badge-inf'},
  ]);
  fill('grid-det', [
    {title:'PD — wiring',      img:images.pd_wiring,       badge:'POSITIVE',cls:'badge-pos'},
    {title:'ND — wiring',      img:images.nd_wiring,       badge:'NEGATIVE',cls:'badge-neg'},
    {title:'PD — solder pads', img:images.pd_soldering,    badge:'POSITIVE',cls:'badge-pos'},
    {title:'ND — solder pads', img:images.nd_soldering,    badge:'NEGATIVE',cls:'badge-neg'},
  ]);

  showTab('result');
}

function fill(id, items) {
  document.getElementById(id).innerHTML = items.map(({title, img, badge, cls}) => `
    <div class="img-card">
      <div class="img-card-hdr">
        <div class="img-card-title">${title}</div>
        <div class="badge ${cls}">${badge}</div>
      </div>
      <img src="${img}" alt="${title}" loading="lazy"/>
    </div>`
  ).join('');
}

function showTab(name) {
  const names = ['result','preprocessing','segmentation','detection'];
  document.querySelectorAll('.tab-btn').forEach((b, i) =>
    b.classList.toggle('active', names[i] === name));
  document.querySelectorAll('.tab-pane').forEach(p => {
    p.classList.remove('active');
    p.classList.remove('fade');
  });
  const pane = document.getElementById('tab-'+name);
  if (pane) {
    pane.classList.add('active');
    void pane.offsetWidth;   // force reflow for animation restart
    pane.classList.add('fade');
  }
}
</script>
</body>
</html>"""


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    url  = f"http://localhost:{port}"

    def _open_browser():
        time.sleep(1.3)
        webbrowser.open(url)

    threading.Thread(target=_open_browser, daemon=True).start()

    print(f"\n  ┌─────────────────────────────────────┐")
    print(f"  │  PCB Inspector running at {url}  │")
    print(f"  │  Press Ctrl+C to stop               │")
    print(f"  └─────────────────────────────────────┘\n")

    app.run(debug=False, host="0.0.0.0", port=port)
