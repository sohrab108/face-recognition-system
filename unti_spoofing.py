# unti_spoofing.py  –  passive liveness / anti-spoofing detection
"""
Anti-spoofing approach: texture analysis + frequency domain analysis.

Two lightweight methods that run on CPU without extra model files:
  1. LBP (Local Binary Pattern) texture variance  – real faces have
     richer micro-texture than printed photos / screens.
  2. High-frequency energy ratio  – printed/screen attacks have
     different frequency signatures compared to real skin.

For production-grade spoofing (3D masks, video replay), replace or
augment with a dedicated model such as:
  - MiniFASNet  (Silent-Face-Anti-Spoofing)
  - CDCN        (Central Difference Convolutional Network)
  - FeatherNet

If you have Silent-Face-Anti-Spoofing ONNX weights, set
SILENT_FACE_MODEL_PATH and the ONNX path will be used automatically.
"""

import cv2
import numpy as np

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:
    _ORT_AVAILABLE = False

# Optional: path to Silent-Face-Anti-Spoofing ONNX model.
# Set to None to use the built-in texture-based fallback.
SILENT_FACE_MODEL_PATH: str | None = None


# ──────────────────────────────────────────────────────────────────────────────
#  Texture-based (no external model)
# ──────────────────────────────────────────────────────────────────────────────

def _lbp_map(gray: np.ndarray) -> np.ndarray:
    """Compute a simplified uniform LBP map (radius=1, 8 neighbours)."""
    h, w = gray.shape
    lbp = np.zeros_like(gray, dtype=np.uint8)
    padded = np.pad(gray, 1, mode='edge')
    center = padded[1:h+1, 1:w+1].astype(np.int16)

    # 8 neighbours clockwise from top-left
    neighbours = [
        padded[0:h,   0:w],    # top-left
        padded[0:h,   1:w+1],  # top
        padded[0:h,   2:w+2],  # top-right
        padded[1:h+1, 2:w+2],  # right
        padded[2:h+2, 2:w+2],  # bottom-right
        padded[2:h+2, 1:w+1],  # bottom
        padded[2:h+2, 0:w],    # bottom-left
        padded[1:h+1, 0:w],    # left
    ]
    for bit, nb in enumerate(neighbours):
        lbp |= ((nb.astype(np.int16) >= center).astype(np.uint8) << bit)
    return lbp


def _texture_score(face_bgr: np.ndarray) -> float:
    """
    Returns a score in [0, 1].
    Higher = more texture complexity = more likely real.
    Typical thresholds:   > 0.35 → real,   < 0.20 → spoof
    """
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64))
    lbp = _lbp_map(gray)
    hist, _ = np.histogram(lbp, bins=256, range=(0, 256))
    hist = hist / (hist.sum() + 1e-6)
    entropy = -np.sum(hist * np.log2(hist + 1e-9))
    # Max possible entropy for 256 bins = log2(256) = 8
    return float(np.clip(entropy / 8.0, 0.0, 1.0))


def _freq_score(face_bgr: np.ndarray) -> float:
    """
    High-frequency energy ratio.
    Real faces contain more high-frequency detail than flat printed images.
    Returns score in [0, 1].  Higher = more HF energy = more likely real.
    """
    gray  = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray  = cv2.resize(gray, (64, 64))
    dft   = np.fft.fft2(gray)
    shift = np.fft.fftshift(dft)
    mag   = np.abs(shift)
    total = mag.sum() + 1e-6

    h, w = gray.shape
    cy, cx = h // 2, w // 2
    # Low-frequency central region (inner 25%)
    r = min(h, w) // 4
    lf_mask = np.zeros((h, w), dtype=bool)
    Y, X = np.ogrid[:h, :w]
    lf_mask[(Y - cy) ** 2 + (X - cx) ** 2 <= r ** 2] = True

    lf_energy = mag[lf_mask].sum()
    hf_ratio  = 1.0 - (lf_energy / total)
    return float(np.clip(hf_ratio, 0.0, 1.0))


# ──────────────────────────────────────────────────────────────────────────────
#  ONNX-based (Silent-Face-Anti-Spoofing) — optional
# ──────────────────────────────────────────────────────────────────────────────

_ort_session = None


def _load_ort_session(model_path: str):
    global _ort_session
    if _ort_session is None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        _ort_session = ort.InferenceSession(model_path, providers=providers)
        print(f"[AntiSpoofing] ONNX model loaded: {model_path}")
    return _ort_session


def _onnx_score(face_bgr: np.ndarray, model_path: str) -> float:
    """
    Run Silent-Face-Anti-Spoofing ONNX model.
    Expects input shape (1, 3, 80, 80) float32, values in [0,1].
    Returns probability of being real (class=1).
    """
    session = _load_ort_session(model_path)
    in_name  = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    inp_shape = session.get_inputs()[0].shape
    h_in = inp_shape[2] if isinstance(inp_shape[2], int) else 80
    w_in = inp_shape[3] if isinstance(inp_shape[3], int) else 80

    rgb   = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    rgb   = cv2.resize(rgb, (w_in, h_in)).astype(np.float32) / 255.0
    blob  = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]  # (1,3,H,W)

    out   = session.run([out_name], {in_name: blob})[0]     # (1, 2)
    probs = _softmax(out[0])
    return float(probs[1])   # probability of real


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


# ──────────────────────────────────────────────────────────────────────────────
#  Public API
# ──────────────────────────────────────────────────────────────────────────────

class AntiSpoofing:
    """
    Passive liveness detector for a cropped face image.

    Parameters
    ----------
    model_path : str | None
        Path to a Silent-Face-Anti-Spoofing ONNX model.
        If None (default), uses the built-in texture + frequency fallback.
    texture_weight : float
        Weight for LBP texture score (0–1).  Used only in fallback mode.
    freq_weight : float
        Weight for frequency score (0–1).  Used only in fallback mode.
    threshold : float
        Minimum score to be classified as "real".
    """

    def __init__(
        self,
        model_path: str | None = SILENT_FACE_MODEL_PATH,
        texture_weight: float = 0.6,
        freq_weight: float = 0.4,
        threshold: float = 0.40,
    ):
        self.model_path     = model_path
        self.texture_weight = texture_weight
        self.freq_weight    = freq_weight
        self.threshold      = threshold

        if model_path and not _ORT_AVAILABLE:
            print("[AntiSpoofing] onnxruntime not available — using fallback.")
            self.model_path = None

    def predict(self, face_bgr: np.ndarray) -> tuple:
        """
        face_bgr : aligned face crop (BGR numpy)
        Returns  : (is_real: bool, score: float)
                   score is probability of being a real face [0, 1]
        """
        if face_bgr is None or face_bgr.size == 0:
            return False, 0.0

        if self.model_path:
            score = _onnx_score(face_bgr, self.model_path)
        else:
            t = _texture_score(face_bgr)
            f = _freq_score(face_bgr)
            score = self.texture_weight * t + self.freq_weight * f

        is_real = score >= self.threshold
        return is_real, round(score, 4)


# ── convenience function ──────────────────────────────────────────────────────
_spoof_detector: AntiSpoofing = None


def is_real_face(face_bgr: np.ndarray, threshold: float = 0.40) -> tuple:
    """
    Module-level convenience wrapper.

    Returns (is_real: bool, score: float).
    """
    global _spoof_detector
    if _spoof_detector is None:
        _spoof_detector = AntiSpoofing(threshold=threshold)
    return _spoof_detector.predict(face_bgr)
