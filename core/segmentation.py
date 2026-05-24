import cv2
import numpy as np
from scipy import ndimage

def segment_pcb(
    gauss: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Histogram thresholding → three binary masks.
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
