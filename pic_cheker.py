# pic_cheker.py  –  image quality check
import cv2
import numpy as np


def is_sharp(frame: np.ndarray, threshold: float = 80.0) -> tuple:
    """
    Returns (is_sharp: bool, laplacian_variance: float).
    A higher variance means a sharper image.
    Typical thresholds:
        < 30   – very blurry / out of focus
        30–80  – acceptable
        > 80   – sharp
    """
    gray     = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return (variance >= threshold), variance


# ── backwards-compatible alias used by older modules ──────────────────────────
def varaince_for_lablacian(frame: np.ndarray, threshold: float = 80.0):
    """Legacy wrapper – returns (is_sharp, variance)."""
    return is_sharp(frame, threshold)

