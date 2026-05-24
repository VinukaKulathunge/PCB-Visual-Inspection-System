import cv2
import time
import numpy as np
from .registration import to_grey

def preprocess(
    img_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Three-step pre-processing pipeline:
      1. Greyscale conversion — Equation (1)
      2. Median filter 7×7
      3. Gaussian LP σ=1
    Returns (gaussian_filtered, grey, median_filtered, elapsed_seconds).
    """
    t0 = time.time()
    grey   = to_grey(img_bgr)
    median = cv2.medianBlur(grey, 7)
    gauss  = cv2.GaussianBlur(median, (0, 0), sigmaX=1, sigmaY=1)
    return gauss, grey, median, round(time.time() - t0, 3)
