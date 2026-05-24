import cv2
import time
import numpy as np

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
                src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
                if M is not None:
                    registered = cv2.warpPerspective(test_bgr, M, (w, h))
        except Exception:
            pass   # silently fall back to unregistered image

    return registered, round(time.time() - t0, 3)
