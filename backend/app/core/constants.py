"""Application-wide constants and canonical string values."""

from enum import Enum


class DetectionType(str, Enum):
    IMAGE = "Image"
    VIDEO = "Video"
    LIVE_CAMERA = "Live Camera"


class ViolationStatus(str, Enum):
    COMPLIANT = "Compliant"
    VIOLATION = "Violation"
    UNCERTAIN = "Uncertain"
    NO_WORKERS = "No Workers Detected"


class AlertStatus(str, Enum):
    PENDING = "Pending"
    REVIEWED = "Reviewed"
    RESOLVED = "Resolved"


ALERT_MESSAGE = "WARNING: Worker detected without a safety helmet."

LABEL_HELMET = "Helmet"
LABEL_NO_HELMET = "No Helmet"
LABEL_UNCERTAIN = "Uncertain"

TRACKER_BYTETRACK = "bytetrack"
TRACKER_IOU = "iou"

# OpenCV BGR bounding box colors (Green=Helmet, Red=No Helmet, Yellow=Uncertain, Blue=Vehicle)
COLOR_HELMET_BGR = (94, 197, 34)       # #22C55E
COLOR_NO_HELMET_BGR = (68, 68, 239)    # #EF4444
COLOR_UNCERTAIN_BGR = (8, 179, 234)    # #EAB308
COLOR_VEHICLE_BGR = (246, 130, 59)     # #3B82F6

# Standard COCO vehicle class IDs for YOLOv8n vehicle detection
VEHICLE_COCO_CLASSES = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_IMAGE_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
ALLOWED_VIDEO_MIME_TYPES = {
    "video/mp4",
    "video/avi",
    "video/x-msvideo",
    "video/quicktime",
    "application/octet-stream",
}

DEFAULT_HELMET_ALIASES = {
    "helmet",
    "hardhat",
    "hard_hat",
    "safety_helmet",
    "with_helmet",
    "wearing_helmet",
    "helmet_on",
    "worker_helmet",
}

DEFAULT_NO_HELMET_ALIASES = {
    "no_helmet",
    "without_helmet",
    "no_hardhat",
    "no_hard_hat",
    "without_hardhat",
    "without_hard_hat",
    "without_safety_helmet",
    "no_safety_helmet",
    "head",
    "helmet_off",
    "person_without_helmet",
    "worker_no_helmet",
    "bare_head",
}

MODEL_SETUP_INSTRUCTIONS = [
    "Collect and annotate a safety helmet dataset with 'Helmet' and 'No Helmet' classes (or use a Roboflow/Kaggle hard-hat dataset).",
    "Open training/train_yolov8_helmet.ipynb in Google Colab with a GPU runtime (T4 or higher).",
    "Configure training/data.yaml and train YOLOv8 until validation mAP50 meets your target.",
    "Download runs/detect/train/weights/best.pt from Colab.",
    "Place the downloaded file at backend/models/best.pt.",
    "Return to this page and click 'Recheck Model' (or restart the FastAPI backend).",
]
