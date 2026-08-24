from pathlib import Path

# مسیر اصلی پروژه
BASE_DIR = Path(__file__).resolve().parent.parent

# پوشه‌ها
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
OUTPUT_DIR = BASE_DIR / "outputs"

# مدل‌ها
PATHS = {
    # Face Detection
    "yunet": MODELS_DIR / "face_detection_yunet_2023mar.onnx",

    # Face Recognition
    "arcface": MODELS_DIR / "arcface_w600k_r50.onnx",

    # SCRFD
    "scrfd": MODELS_DIR / "scrfd500",

    # Anti Spoofing
    "anti_spoofing_model": MODELS_DIR / "model.pth",
    "anti_spoofing_aux": MODELS_DIR / "model (1).pth",

    # Segmentation
    "deeplab": MODELS_DIR / "deeplabv3_resnet101_coco-586e9e4e.pth",

    # Data
    "employees": DATA_DIR / "employee",

    # Output
    "logs": LOGS_DIR,
    "outputs": OUTPUT_DIR,
}