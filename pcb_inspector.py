import os
import time
import base64
import threading
import webbrowser

import cv2
import numpy as np
from scipy import ndimage
from skimage import measure
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# ==========================================
# Embedded Frontend (HTML + CSS + JS)
# ==========================================
INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>PCB Inspector</title>
    <style>
        :root {
            --bg-dark: #121212;
            --bg-panel: #1e1e1e;
            --text-primary: #ffffff;
            --text-secondary: #aaaaaa;
            --accent: #bb86fc;
            --positive: #ff8c42;
            --negative: #3d9cff;
        }
        body { margin: 0; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: var(--bg-dark); color: var(--text-primary); }
        .app-container { display: flex; height: 100vh; }
        .sidebar { width: 320px; background-color: var(--bg-panel); padding: 20px; box-sizing: border-box; overflow-y: auto; border-right: 1px solid #333; }
        .upload-section { display: flex; flex-direction: column; gap: 15px; margin-bottom: 20px; }
        .drop-zone { border: 2px dashed #444; padding: 20px; text-align: center; cursor: pointer; border-radius: 8px; transition: 0.3s; }
        .drop-zone:hover { border-color: var(--accent); }
        #run-btn { width: 100%; padding: 12px; background-color: var(--accent); color: #000; border: none; border-radius: 4px; font-weight: bold; cursor: pointer; font-size: 16px; }
        #run-btn:disabled { background-color: #444; cursor: not-allowed; color: #888; }
        .progress { margin-top: 20px; background: #333; border-radius: 4px; height: 20px; position: relative; overflow: hidden; }
        .progress-bar { height: 100%; width: 0%; background-color: var(--accent); transition: width 0.3s; }
        #progress-text { position: absolute; top: 0; left: 0; width: 100%; text-align: center; font-size: 12px; line-height: 20px; }
        .stats { margin-top: 20px; border-top: 1px solid #444; padding-top: 20px; }
        .defect-item { margin: 5px 0; padding: 5px; border-left: 4px solid; background: #2a2a2a; }
        .defect-item.positive { border-color: var(--positive); }
        .defect-item.negative { border-color: var(--negative); }
        .main-content { flex: 1; display: flex; flex-direction: column; overflow-y: auto; }
        .tabs { display: flex; background-color: var(--bg-panel); border-bottom: 1px solid #333; }
        .tab-btn { padding: 15px 25px; background: none; border: none; color: var(--text-secondary); cursor: pointer; font-size: 16px; outline: none; }
        .tab-btn.active { color: var(--accent); border-bottom: 2px solid var(--accent); }
        .tab-content { display: none; padding: 20px; }
        .tab-content.active { display: block; }
        .image-view img { max-width: 100%; border: 1px solid #333; margin-bottom: 20px; }
        .image-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
        .image-grid img { width: 100%; border: 1px solid #333; }
    </style>
</head>
<body>
    <div class="app-container">
        <aside class="sidebar">
            <h2>PCB Inspector</h2>
            <div class="upload-section">
                <div class="drop-zone" id="drop-template">
                    <span>Upload Template</span>
                    <input type="file" id="template-input" accept="image/*" hidden>
                    <img id="template-preview" style="display:none; max-width: 100%;">
                </div>
                <div class="drop-zone" id="drop-test">
                    <span>Upload Test Board</span>
                    <input type="file" id="test-input" accept="image/*" hidden>
                    <img id="test-preview" style="display:none; max-width: 100%;">
                </div>
            </div>
            <button id="run-btn" disabled>Run Inspection</button>
            <div class="progress" id="progress" style="display:none;">
                <div class="progress-bar" id="progress-bar"></div>
                <div id="progress-text">Processing...</div>
            </div>
            <div class="stats" id="stats" style="display:none;">
                <h3>Summary</h3>
                <p>Total Defects: <span id="defect-count">0</span></p>
                <div id="defect-list"></div>
                <h4>Timing</h4>
                <pre id="timing-info"></pre>
            </div>
        </aside>
        <main class="main-content">
            <div class="tabs">
                <button class="tab-btn active" data-tab="result-tab">Result</button>
                <button class="tab-btn" data-tab="preprocess-tab">Pre-processing</button>
                <button class="tab-btn" data-tab="segment-tab">Segmentation</button>
                <button class="tab-btn" data-tab="detect-tab">Detection</button>
            </div>
            <div class="tab-content active" id="result-tab">
                <div class="image-view">
                    <h3>Result</h3><img id="res-result">
                    <h3>Overlay</h3><img id="res-overlay">
                </div>
            </div>
            <div class="tab-content" id="preprocess-tab">
                <div class="image-grid">
                    <div><h3>Grey</h3><img id="res-grey"></div>
                    <div><h3>Median</h3><img id="res-median"></div>
                    <div><h3>Gaussian</h3><img id="res-gauss"></div>
                </div>
            </div>
            <div class="tab-content" id="segment-tab">
                <div class="image-grid">
                    <div><h3>Wiring Tracks</h3><img id="res-seg-wiring"></div>
                    <div><h3>Soldering Pads</h3><img id="res-seg-soldering"></div>
                    <div><h3>Holes</h3><img id="res-seg-holes"></div>
                </div>
            </div>
            <div class="tab-content" id="detect-tab">
                <div class="image-grid">
                    <div><h3>Wiring Positive</h3><img id="res-pd-wiring"></div>
                    <div><h3>Wiring Negative</h3><img id="res-nd-wiring"></div>
                    <div><h3>Soldering Positive</h3><img id="res-pd-soldering"></div>
                    <div><h3>Soldering Negative</h3><img id="res-nd-soldering"></div>
                </div>
            </div>
        </main>
    </div>
    <script>
        const templateInput = document.getElementById('template-input');
        const testInput = document.getElementById('test-input');
        const runBtn = document.getElementById('run-btn');

        function setupDropZone(id, inputEl, previewId) {
            const zone = document.getElementById(id);
            const preview = document.getElementById(previewId);
            zone.addEventListener('click', () => inputEl.click());
            zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.style.borderColor = 'var(--accent)'; });
            zone.addEventListener('dragleave', () => { zone.style.borderColor = '#444'; });
            zone.addEventListener('drop', (e) => {
                e.preventDefault(); zone.style.borderColor = '#444';
                if (e.dataTransfer.files.length) {
                    inputEl.files = e.dataTransfer.files;
                    updatePreview(inputEl, preview, zone.querySelector('span'));
                }
            });
            inputEl.addEventListener('change', () => {
                if (inputEl.files.length) updatePreview(inputEl, preview, zone.querySelector('span'));
            });
        }

        function updatePreview(inputEl, previewEl, textEl) {
            const file = inputEl.files[0];
            const reader = new FileReader();
            reader.onload = (e) => {
                previewEl.src = e.target.result;
                previewEl.style.display = 'block';
                textEl.style.display = 'none';
                checkReady();
            };
            reader.readAsDataURL(file);
        }

        function checkReady() {
            if (templateInput.files.length && testInput.files.length) runBtn.disabled = false;
        }

        setupDropZone('drop-template', templateInput, 'template-preview');
        setupDropZone('drop-test', testInput, 'test-preview');

        runBtn.addEventListener('click', async () => {
            runBtn.disabled = true;
            document.getElementById('progress').style.display = 'block';
            const pbar = document.getElementById('progress-bar');
            const ptext = document.getElementById('progress-text');
            pbar.style.width = '20%'; ptext.innerText = 'Uploading...';
            
            const formData = new FormData();
            formData.append('template', templateInput.files[0]);
            formData.append('test', testInput.files[0]);
            
            try {
                const response = await fetch('/inspect', { method: 'POST', body: formData });
                pbar.style.width = '80%'; ptext.innerText = 'Processing...';
                const data = await response.json();
                
                if (data.error) { alert(data.error); return; }
                pbar.style.width = '100%'; ptext.innerText = 'Done!';
                displayResults(data);
            } catch (e) {
                alert("Error: " + e.message);
            } finally {
                runBtn.disabled = false;
                setTimeout(() => document.getElementById('progress').style.display = 'none', 2000);
            }
        });

        function displayResults(data) {
            document.getElementById('stats').style.display = 'block';
            document.getElementById('defect-count').innerText = data.defect_count;
            const timingStr = Object.entries(data.timing).map(([k,v]) => `${k}: ${v.toFixed(3)}s`).join('\\n');
            document.getElementById('timing-info').innerText = timingStr;
            
            const list = document.getElementById('defect-list');
            list.innerHTML = '';
            data.defects.forEach(d => {
                const div = document.createElement('div');
                div.className = `defect-item ${d.polarity}`;
                div.innerHTML = `<strong>${d.type}</strong><br>${d.region} | Area: ${d.area}`;
                list.appendChild(div);
            });
            
            const imgMap = {
                'res-result': data.images.result,
                'res-overlay': data.images.overlay,
                'res-grey': data.images.grey_scale,
                'res-median': data.images.median_filtered,
                'res-gauss': data.images.gauss_filtered,
                'res-seg-wiring': data.images.seg_wiring,
                'res-seg-soldering': data.images.seg_soldering,
                'res-seg-holes': data.images.seg_holes,
                'res-pd-wiring': data.images.pd_wiring,
                'res-nd-wiring': data.images.nd_wiring,
                'res-pd-soldering': data.images.pd_soldering,
                'res-nd-soldering': data.images.nd_soldering
            };
            for (const [id, src] of Object.entries(imgMap)) {
                if (src) document.getElementById(id).src = src;
            }
        }

        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                btn.classList.add('active');
                document.getElementById(btn.dataset.tab).classList.add('active');
            });
        });
    </script>
</body>
</html>
"""

# ==========================================
# Helper Functions
# ==========================================
def load_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

def encode_image(img, ext=".png"):
    if img is None: return ""
    success, encoded = cv2.imencode(ext, img)
    if not success: return ""
    b64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"

def get_bounding_square(prop, shape):
    r0, c0, r1, c1 = prop.bbox
    center_r, center_c = prop.centroid
    radius_r = max(center_r - r0, r1 - center_r)
    radius_c = max(center_c - c0, c1 - center_c)
    r = max(radius_r, radius_c)
    pad = 5
    R0 = max(0, int(center_r - r - pad))
    C0 = max(0, int(center_c - r - pad))
    R1 = min(shape[0], int(center_r + r + pad))
    C1 = min(shape[1], int(center_c + r + pad))
    return R0, C0, R1, C1

def count_components(crop):
    labels = measure.label(crop, connectivity=2)
    return labels.max()

def area_filter(binary_img, min_area=50):
    labels = measure.label(binary_img, connectivity=2)
    props = measure.regionprops(labels)
    filtered = np.zeros_like(binary_img)
    for prop in props:
        if prop.area >= min_area:
            filtered[labels == prop.label] = 1
    return filtered

# ==========================================
# Core Processing Stages
# ==========================================
def register_images(template_bgr, test_bgr):
    start = time.time()
    orb = cv2.ORB_create(10000)
    kp1, des1 = orb.detectAndCompute(template_bgr, None)
    kp2, des2 = orb.detectAndCompute(test_bgr, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    if des1 is None or des2 is None:
        h, w = template_bgr.shape[:2]
        return cv2.resize(test_bgr, (w, h)), time.time() - start
        
    matches = bf.match(des2, des1)
    matches = sorted(matches, key=lambda x: x.distance)
    elapsed = time.time() - start
    
    if len(matches) < 4:
        h, w = template_bgr.shape[:2]
        return cv2.resize(test_bgr, (w, h)), elapsed
        
    src_pts = np.float32([kp2[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    
    h, w = template_bgr.shape[:2]
    if H is not None:
        return cv2.warpPerspective(test_bgr, H, (w, h)), elapsed
    else:
        return cv2.resize(test_bgr, (w, h)), elapsed

def preprocess(img_bgr):
    start = time.time()
    grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    median = cv2.medianBlur(grey, 7)
    gauss = cv2.GaussianBlur(median, (5, 5), 1.0)
    return gauss, grey, median, time.time() - start

def segment_pcb(gauss_img):
    start = time.time()
    wiring_tracks = cv2.inRange(gauss_img, 96, 139)
    wiring_tracks = (wiring_tracks > 0).astype(np.uint8)
    
    soldering_pads = cv2.inRange(gauss_img, 141, 255)
    soldering_pads = (soldering_pads > 0).astype(np.uint8)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    wiring_tracks = cv2.morphologyEx(wiring_tracks, cv2.MORPH_CLOSE, kernel)
    soldering_pads = cv2.morphologyEx(soldering_pads, cv2.MORPH_CLOSE, kernel)
    
    sp_filled = ndimage.binary_fill_holes(soldering_pads).astype(np.uint8)
    holes = sp_filled - soldering_pads
    holes = cv2.morphologyEx(holes, cv2.MORPH_CLOSE, kernel)
    
    return wiring_tracks, soldering_pads, holes, time.time() - start

def detect_defects(test_seg, tmpl_seg):
    pd = np.maximum(0, test_seg.astype(np.int16) - tmpl_seg.astype(np.int16)).astype(np.uint8)
    nd = np.maximum(0, tmpl_seg.astype(np.int16) - test_seg.astype(np.int16)).astype(np.uint8)
    return area_filter(pd, min_area=50), area_filter(nd, min_area=50)

def classify_defects(pd_wt, nd_wt, pd_sp, nd_sp, pd_holes, nd_holes, sp_tmpl, wt_tmpl, wt_test):
    defects = []
    
    # 1. Wiring Tracks Positive
    labels = measure.label(pd_wt, connectivity=2)
    for prop in measure.regionprops(labels):
        R0, C0, R1, C1 = get_bounding_square(prop, pd_wt.shape)
        N = count_components(wt_tmpl[R0:R1, C0:C1])
        has_sp = np.any(sp_tmpl[R0:R1, C0:C1])
        
        d_type = "Unknown"
        if N == 0: d_type = "Spurious Copper"
        elif N == 1: d_type = "Spur" if has_sp else "Excessive Short"
        elif N == 2: d_type = "Short"
        elif N > 2: d_type = "Conductor Too Close"
            
        defects.append({"type": d_type, "polarity": "positive", "region": "wiring_tracks", 
                        "bbox": prop.bbox, "centroid": [int(x) for x in prop.centroid], "area": prop.area})

    # 2. Wiring Tracks Negative
    labels = measure.label(nd_wt, connectivity=2)
    for prop in measure.regionprops(labels):
        R0, C0, R1, C1 = get_bounding_square(prop, nd_wt.shape)
        N = count_components(wt_tmpl[R0:R1, C0:C1])
        N1 = count_components(wt_test[R0:R1, C0:C1])
        has_sp = np.any(sp_tmpl[R0:R1, C0:C1])
        
        d_type = "Unknown"
        if N > 2: d_type = "Conductor Too Close"
        elif N == 1:
            if N1 == 2: d_type = "Open Circuit"
            elif not has_sp and N1 == 0: d_type = "Missing Conductor"
            elif N1 == 1: d_type = "Pinhole" if prop.area < 100 else "Mouse Bite"
            elif N1 == 0 and not has_sp: d_type = "Missing Conductor"
            
        defects.append({"type": d_type, "polarity": "negative", "region": "wiring_tracks", 
                        "bbox": prop.bbox, "centroid": [int(x) for x in prop.centroid], "area": prop.area})
                        
    # 3. Soldering Pads
    labels = measure.label(pd_sp, connectivity=2)
    for prop in measure.regionprops(labels):
        defects.append({"type": "Under Etch" if prop.area > 1200 else "Spur", 
                        "polarity": "positive", "region": "soldering_pads", 
                        "bbox": prop.bbox, "centroid": [int(x) for x in prop.centroid], "area": prop.area})
                        
    labels = measure.label(nd_sp, connectivity=2)
    for prop in measure.regionprops(labels):
        defects.append({"type": "Over Etch" if prop.area > 1200 else "Mouse Bite", 
                        "polarity": "negative", "region": "soldering_pads", 
                        "bbox": prop.bbox, "centroid": [int(x) for x in prop.centroid], "area": prop.area})
                        
    # 4. Holes
    for img_map, polarity in [(pd_holes, "positive"), (nd_holes, "negative")]:
        labels = measure.label(img_map, connectivity=2)
        for prop in measure.regionprops(labels):
            mask = (labels == prop.label).astype(np.uint8)
            hu = cv2.HuMoments(cv2.moments(mask))
            hu2 = (hu[1][0] * 1e5) if hu is not None else 0
            
            if hu2 < 20: d_type = "Pinhole" if polarity == "positive" else "Missing Hole"
            elif 20 <= hu2 <= 3000: d_type = "Wrong Size Hole (Big)" if polarity == "positive" else "Wrong Size Hole (Small)"
            else: d_type = "Breakout"
                
            defects.append({"type": d_type, "polarity": polarity, "region": "holes", 
                            "bbox": prop.bbox, "centroid": [int(x) for x in prop.centroid], "area": prop.area})
                            
    return defects

def inspect_pcb(template_bytes, test_bytes):
    t_start = time.time()
    timing = {}
    
    template_bgr = load_image(template_bytes)
    test_bgr = load_image(test_bytes)
    
    registered, t_reg = register_images(template_bgr, test_bgr)
    timing["registration"] = t_reg
    
    tmpl_gauss, tmpl_grey, tmpl_median, t_pre1 = preprocess(template_bgr)
    test_gauss, test_grey, test_median, t_pre2 = preprocess(registered)
    timing["preprocessing"] = t_pre1 + t_pre2
    
    wt_tmpl, sp_tmpl, h_tmpl, t_seg1 = segment_pcb(tmpl_gauss)
    wt_test, sp_test, h_test, t_seg2 = segment_pcb(test_gauss)
    timing["segmentation"] = t_seg1 + t_seg2
    
    t0 = time.time()
    pd_wt, nd_wt = detect_defects(wt_test, wt_tmpl)
    pd_sp, nd_sp = detect_defects(sp_test, sp_tmpl)
    pd_h, nd_h = detect_defects(h_test, h_tmpl)
    timing["detection"] = time.time() - t0
    
    t0 = time.time()
    defects = classify_defects(pd_wt, nd_wt, pd_sp, nd_sp, pd_h, nd_h, sp_tmpl, wt_tmpl, wt_test)
    timing["classification"] = time.time() - t0
    timing["total"] = time.time() - t_start
    
    overlay = template_bgr.copy()
    overlay[(pd_wt | pd_sp | pd_h) == 1] = [66, 140, 255]
    overlay[(nd_wt | nd_sp | nd_h) == 1] = [255, 156, 61]
    
    result_img = overlay.copy()
    for d in defects:
        r0, c0, r1, c1 = d["bbox"]
        color = (66, 140, 255) if d["polarity"] == "positive" else (255, 156, 61)
        cv2.rectangle(result_img, (c0, r0), (c1, r1), color, 2)
        cv2.putText(result_img, d["type"], (c0, max(r0-5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    return {
        "timing": timing, "defect_count": len(defects), "defects": defects,
        "images": {
            "template": encode_image(template_bgr),
            "registered": encode_image(registered),
            "grey_scale": encode_image(test_grey),
            "median_filtered": encode_image(test_median),
            "gauss_filtered": encode_image(test_gauss),
            "seg_wiring": encode_image(wt_test * 255),
            "seg_soldering": encode_image(sp_test * 255),
            "seg_holes": encode_image(h_test * 255),
            "pd_wiring": encode_image(pd_wt * 255),
            "nd_wiring": encode_image(nd_wt * 255),
            "pd_soldering": encode_image(pd_sp * 255),
            "nd_soldering": encode_image(nd_sp * 255),
            "overlay": encode_image(overlay),
            "result": encode_image(result_img)
        }
    }

# ==========================================
# Web Server Routes
# ==========================================
@app.route("/")
def index():
    return render_template_string(INDEX_HTML)

@app.route("/inspect", methods=["POST"])
def inspect():
    if "template" not in request.files or "test" not in request.files:
        return jsonify({"error": "Missing template or test image"}), 400
    
    result = inspect_pcb(request.files["template"].read(), request.files["test"].read())
    return jsonify(result)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    threading.Timer(1.25, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    app.run(host="0.0.0.0", port=port, debug=False)
