# maskD.py  –  face mask detection using torchvision + MobileNetV2
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Pre-processing pipeline for a cropped face image (BGR numpy)
_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Labels: 0 = no mask, 1 = mask
LABELS = ["No Mask", "Mask"]


class MaskDetector:
    """
    Lightweight mask classifier built on MobileNetV2.
    Uses pre-trained ImageNet weights and a 2-class head.

    Note: For production accuracy, fine-tune on a mask dataset
    (e.g. Face Mask Detection Dataset on Kaggle).
    The model here uses ImageNet weights as a strong feature backbone.
    Replace model_path with your fine-tuned .pth if available.
    """

    def __init__(self, model_path: str = None):
        base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        base.classifier[1] = nn.Linear(base.last_channel, 2)

        if model_path:
            state = torch.load(model_path, map_location=DEVICE)
            base.load_state_dict(state)
            print(f"[MaskDetector] loaded weights from {model_path}")
        else:
            print("[MaskDetector] using ImageNet pre-trained backbone (no fine-tuned weights loaded)")

        self.model = base.eval().to(DEVICE)

    def predict(self, face_bgr) -> tuple:
        """
        face_bgr : aligned face crop (BGR numpy, any size)
        Returns  : (label: str, confidence: float)
                   label is "Mask" or "No Mask"
        """
        if face_bgr is None or face_bgr.size == 0:
            return "Unknown", 0.0

        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        tensor = _transform(rgb).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            conf = probs[0][pred].item()

        return LABELS[pred], conf


# Module-level singleton (lazy-loaded on first call)
_detector: MaskDetector = None


def mask(face_bgr, model_path: str = None) -> tuple:
    """
    Convenience function — wraps MaskDetector singleton.

    face_bgr  : aligned face crop (BGR numpy)
    model_path: optional path to fine-tuned weights (.pth)
    Returns   : (label: str, confidence: float)
    """
    global _detector
    if _detector is None:
        _detector = MaskDetector(model_path=model_path)
    return _detector.predict(face_bgr)
