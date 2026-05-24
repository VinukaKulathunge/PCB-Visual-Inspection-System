import base64
import cv2
import numpy as np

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
