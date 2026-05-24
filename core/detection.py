import numpy as np
from skimage import measure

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
    Returns (PD, ND) area-filtered.
    """
    pd = np.clip(
        test_seg.astype(np.int16) - tmpl_seg.astype(np.int16), 0, 1
    ).astype(np.uint8)
    nd = np.clip(
        tmpl_seg.astype(np.int16) - test_seg.astype(np.int16), 0, 1
    ).astype(np.uint8)
    return area_filter(pd), area_filter(nd)
