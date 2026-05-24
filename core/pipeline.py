import time
import cv2

from utils.image_utils import (
    load_image, encode_image, grey_to_bgr, binary_to_bgr, 
    draw_annotated_result, draw_diff_overlay
)
from core.registration import register_images
from core.preprocessing import preprocess
from core.segmentation import segment_pcb
from core.detection import detect_defects
from core.classification import (
    classify_wiring_positive, classify_wiring_negative,
    classify_soldering_positive, classify_soldering_negative,
    classify_holes
)

def inspect_pcb(template_bytes: bytes, test_bytes: bytes) -> dict:
    """
    Full 5-stage inspection pipeline.
    """
    timing = {}

    # Load
    tmpl_bgr = load_image(template_bytes)
    test_bgr = load_image(test_bytes)
    h, w = tmpl_bgr.shape[:2]
    test_bgr = cv2.resize(test_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    # Stage 1 — Registration
    registered, timing["registration"] = register_images(tmpl_bgr, test_bgr)

    # Stage 2 — Pre-processing
    t0 = time.time()
    gauss_tmpl, grey_tmpl, med_tmpl, _ = preprocess(tmpl_bgr)
    gauss_test, grey_test, med_test, _ = preprocess(registered)
    timing["preprocessing"] = round(time.time() - t0, 3)

    # Stage 3 — Segmentation
    t0 = time.time()
    wt_tmpl, sp_tmpl, h_tmpl = segment_pcb(gauss_tmpl)
    wt_test, sp_test, h_test = segment_pcb(gauss_test)
    timing["segmentation"] = round(time.time() - t0, 3)

    # Stage 4 — Detection
    t0 = time.time()
    pd_wt, nd_wt = detect_defects(wt_test, wt_tmpl)
    pd_sp, nd_sp = detect_defects(sp_test, sp_tmpl)
    pd_h,  nd_h  = detect_defects(h_test,  h_tmpl)
    timing["detection"] = round(time.time() - t0, 3)

    # Stage 5 — Classification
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

    # Visualisation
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
