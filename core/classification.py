import cv2
import numpy as np
from skimage import measure

def _neighbourhood_crop(binary: np.ndarray, centroid: tuple[int, int], max_r: int) -> np.ndarray:
    r, c = centroid
    r0 = max(0, r - max_r);  r1 = min(binary.shape[0], r + max_r)
    c0 = max(0, c - max_r);  c1 = min(binary.shape[1], c + max_r)
    return binary[r0:r1, c0:c1]

def _region_radius(region) -> int:
    return max(
        region.bbox[2] - region.bbox[0],
        region.bbox[3] - region.bbox[1],
    ) // 2 + 1

def _make_defect(defect_type: str, polarity: str, region: str, skimage_region) -> dict:
    return {
        "type":     defect_type,
        "polarity": polarity,
        "region":   region,
        "bbox":     list(skimage_region.bbox),         # [r0, c0, r1, c1]
        "centroid": [int(skimage_region.centroid[0]), int(skimage_region.centroid[1])],
        "area":     int(skimage_region.area),
    }

def classify_wiring_positive(pd_wt: np.ndarray, sp_tmpl: np.ndarray) -> list[dict]:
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

def classify_wiring_negative(nd_wt: np.ndarray, sp_tmpl: np.ndarray, wt_test: np.ndarray) -> list[dict]:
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

def classify_soldering_positive(pd_sp: np.ndarray) -> list[dict]:
    defects = []
    for region in measure.regionprops(measure.label(pd_sp, connectivity=2)):
        dtype = "Under Etch" if region.area > 1200 else "Spur"
        defects.append(_make_defect(dtype, "positive", "soldering_pads", region))
    return defects

def classify_soldering_negative(nd_sp: np.ndarray) -> list[dict]:
    defects = []
    for region in measure.regionprops(measure.label(nd_sp, connectivity=2)):
        dtype = "Over Etch" if region.area > 1200 else "Mouse Bite"
        defects.append(_make_defect(dtype, "negative", "soldering_pads", region))
    return defects

def _hu2_moment(binary_patch: np.ndarray) -> float:
    m  = cv2.moments((binary_patch * 255).astype(np.uint8))
    hu = cv2.HuMoments(m)
    return float(abs(hu[1][0]))

def _classify_hole_shape(binary_patch: np.ndarray, polarity: str) -> str:
    hu2 = _hu2_moment(binary_patch)
    if hu2 < 20e-5:
        shape = "circle"
    elif hu2 < 3000e-5:
        shape = "ring"
    else:
        shape = "half-moon"

    mapping = {
        "positive": {"circle": "Pinhole", "ring": "Wrong Size Hole (Big)", "half-moon": "Breakout"},
        "negative": {"circle": "Missing Hole", "ring": "Wrong Size Hole (Small)", "half-moon": "Breakout"},
    }
    return mapping[polarity][shape]

def classify_holes(pd_holes: np.ndarray, nd_holes: np.ndarray) -> list[dict]:
    defects = []
    for binary, polarity in [(pd_holes, "positive"), (nd_holes, "negative")]:
        for region in measure.regionprops(measure.label(binary, connectivity=2)):
            r0, c0, r1, c1 = region.bbox
            patch      = binary[r0:r1, c0:c1]
            dtype      = _classify_hole_shape(patch, polarity)
            defects.append(_make_defect(dtype, polarity, "holes", region))
    return defects
