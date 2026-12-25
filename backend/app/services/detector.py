"""YOLOv8 + OpenCV safety helmet detection engine.

IMPORTANT:
This engine NEVER fabricates or randomizes predictions. If backend/models/best.pt
is not present or cannot be loaded, ModelNotConfiguredError is raised so API
routes return a transparent 503 error with setup instructions.
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import subprocess
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.config import BACKEND_DIR, get_settings
from app.core.constants import (
    COLOR_HELMET_BGR,
    COLOR_NO_HELMET_BGR,
    COLOR_VEHICLE_BGR,
    DEFAULT_HELMET_ALIASES,
    DEFAULT_NO_HELMET_ALIASES,
    LABEL_HELMET,
    LABEL_NO_HELMET,
    MODEL_SETUP_INSTRUCTIONS,
    VEHICLE_COCO_CLASSES,
)

logger = logging.getLogger(__name__)


class ModelNotConfiguredError(RuntimeError):
    """Raised when the trained YOLOv8 weights file (best.pt) is missing or invalid."""

    def __init__(self, message: str, model_path: str) -> None:
        super().__init__(message)
        self.message = message
        self.model_path = model_path


@dataclass
class RawDetection:
    label: str           # Canonical: "Helmet" | "No Helmet"
    raw_class: str       # Original class name from best.pt
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: Optional[int] = None


def _normalize_class_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _ensure_ultralytics_config_dir() -> None:
    """Prevent Ultralytics PermissionError when %APPDATA% is not writable."""
    if os.environ.get("YOLO_CONFIG_DIR"):
        return
    fallback_dir = BACKEND_DIR / ".ultralytics"
    appdata = os.environ.get("APPDATA")
    if appdata:
        settings_file = Path(appdata) / "Ultralytics" / "settings.json"
        try:
            if settings_file.exists():
                with settings_file.open("rb"):
                    return
            settings_file.parent.mkdir(parents=True, exist_ok=True)
            return
        except OSError:
            pass
    fallback_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(fallback_dir)


def map_class_names(names: Dict[int, str]) -> Tuple[Dict[int, str], List[str], List[str], List[str]]:
    """Map model class IDs to canonical labels ('Helmet' or 'No Helmet')."""
    settings = get_settings()
    helmet_aliases = DEFAULT_HELMET_ALIASES | {
        _normalize_class_name(item) for item in settings.custom_helmet_classes
    }
    no_helmet_aliases = DEFAULT_NO_HELMET_ALIASES | {
        _normalize_class_name(item) for item in settings.custom_no_helmet_classes
    }

    id_to_canonical: Dict[int, str] = {}
    mapped_helmet: List[str] = []
    mapped_no_helmet: List[str] = []
    unmapped: List[str] = []

    for cls_id, raw_name in names.items():
        norm = _normalize_class_name(raw_name)
        if norm in no_helmet_aliases:
            id_to_canonical[int(cls_id)] = LABEL_NO_HELMET
            mapped_no_helmet.append(str(raw_name))
        elif norm in helmet_aliases:
            id_to_canonical[int(cls_id)] = LABEL_HELMET
            mapped_helmet.append(str(raw_name))
        else:
            unmapped.append(str(raw_name))

    return id_to_canonical, mapped_helmet, mapped_no_helmet, unmapped


def calculate_compliance(helmet_count: int, total_workers: int) -> float:
    """Safety Compliance (%) = (Workers Wearing Helmets / Total Workers Detected) * 100."""
    if total_workers <= 0:
        return 0.0
    return round((helmet_count / total_workers) * 100.0, 2)


def draw_detections(
    frame: np.ndarray,
    detections: List[RawDetection],
    vehicle_detections: Optional[List[RawDetection]] = None,
) -> np.ndarray:
    """Draw crisp green (Helmet), red (No Helmet), and blue (Vehicle) bounding boxes."""
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    thickness = max(2, int(round(min(height, width) / 360)))
    font_scale = max(0.48, min(0.95, min(height, width) / 1100))
    font_thickness = max(1, thickness - 1)
    font = cv2.FONT_HERSHEY_SIMPLEX

    combined: List[Tuple[RawDetection, Tuple[int, int, int]]] = []
    for det in (vehicle_detections or []):
        combined.append((det, COLOR_VEHICLE_BGR))
    for det in detections:
        color = COLOR_HELMET_BGR if det.label == LABEL_HELMET else COLOR_NO_HELMET_BGR
        combined.append((det, color))

    for det, color in combined:
        x1 = max(0, min(width - 1, int(round(det.x1))))
        y1 = max(0, min(height - 1, int(round(det.y1))))
        x2 = max(0, min(width - 1, int(round(det.x2))))
        y2 = max(0, min(height - 1, int(round(det.y2))))
        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        caption = f"{det.label} {det.confidence * 100:.1f}%"
        if det.track_id is not None:
            caption = f"#{det.track_id} {caption}"

        (text_w, text_h), baseline = cv2.getTextSize(caption, font, font_scale, font_thickness)
        pad_x = 6
        pad_y = 5
        pill_h = text_h + baseline + pad_y * 2
        pill_w = text_w + pad_x * 2

        label_y1 = y1 - pill_h if y1 - pill_h >= 0 else y1
        label_y2 = label_y1 + pill_h
        label_x2 = min(width, x1 + pill_w)
        cv2.rectangle(annotated, (x1, label_y1), (label_x2, label_y2), color, -1)

        text_org = (x1 + pad_x, label_y2 - baseline - pad_y)
        cv2.putText(annotated, caption, text_org, font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)

    return annotated


def crop_vehicle_image(
    frame: np.ndarray,
    det: RawDetection,
    pad_ratio: float = 0.08,
) -> Optional[np.ndarray]:
    """Crop a padded vehicle region from a BGR OpenCV frame."""
    height, width = frame.shape[:2]
    bw = max(1.0, det.x2 - det.x1)
    bh = max(1.0, det.y2 - det.y1)
    pad_x = bw * pad_ratio
    pad_y = bh * pad_ratio

    x1 = max(0, int(round(det.x1 - pad_x)))
    y1 = max(0, int(round(det.y1 - pad_y)))
    x2 = min(width, int(round(det.x2 + pad_x)))
    y2 = min(height, int(round(det.y2 + pad_y)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return frame[y1:y2, x1:x2].copy()


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


@dataclass
class _TrackState:
    track_id: int
    box: Tuple[float, float, float, float]
    label: str
    last_seen_frame: int
    helmet_votes: int = 0
    no_helmet_votes: int = 0

    @property
    def majority_label(self) -> str:
        return LABEL_NO_HELMET if self.no_helmet_votes > self.helmet_votes else LABEL_HELMET


class SimpleIoUTracker:
    """Lightweight greedy IoU tracker to reduce double-counting across video frames."""

    def __init__(self, iou_threshold: float = 0.30, max_age_frames: int = 20) -> None:
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self._next_id = 1
        self._active: Dict[int, _TrackState] = {}
        self.all_tracks: Dict[int, _TrackState] = {}

    def update(self, detections: List[RawDetection], frame_idx: int) -> List[RawDetection]:
        # Expire stale tracks from active matching pool (retain in all_tracks for final count)
        stale_ids = [
            tid for tid, st in self._active.items() if frame_idx - st.last_seen_frame > self.max_age_frames
        ]
        for tid in stale_ids:
            del self._active[tid]

        matched_track_ids: set[int] = set()
        for det in detections:
            det_box = (det.x1, det.y1, det.x2, det.y2)
            best_tid: Optional[int] = None
            best_iou = self.iou_threshold

            for tid, state in self._active.items():
                if tid in matched_track_ids:
                    continue
                score = compute_iou(det_box, state.box)
                if score >= best_iou:
                    best_iou = score
                    best_tid = tid

            if best_tid is not None:
                state = self._active[best_tid]
                state.box = det_box
                state.label = det.label
                state.last_seen_frame = frame_idx
                if det.label == LABEL_HELMET:
                    state.helmet_votes += 1
                else:
                    state.no_helmet_votes += 1
                matched_track_ids.add(best_tid)
                det.track_id = best_tid
            else:
                tid = self._next_id
                self._next_id += 1
                state = _TrackState(
                    track_id=tid,
                    box=det_box,
                    label=det.label,
                    last_seen_frame=frame_idx,
                    helmet_votes=1 if det.label == LABEL_HELMET else 0,
                    no_helmet_votes=1 if det.label == LABEL_NO_HELMET else 0,
                )
                self._active[tid] = state
                self.all_tracks[tid] = state
                matched_track_ids.add(tid)
                det.track_id = tid

        return detections

    def summary_counts(self) -> Tuple[int, int, int]:
        """Return (total_workers, helmet_count, no_helmet_count) using majority vote per track."""
        helmet = 0
        no_helmet = 0
        for state in self.all_tracks.values():
            if state.majority_label == LABEL_NO_HELMET:
                no_helmet += 1
            else:
                helmet += 1
        return helmet + no_helmet, helmet, no_helmet


def transcode_to_h264(input_path: Path, output_path: Path) -> str:
    """Re-encode an OpenCV-written MP4 into browser-friendly H.264 MP4 via imageio-ffmpeg.

    Returns the codec label ('h264' or fallback 'mp4v').
    """
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        logger.warning("imageio-ffmpeg unavailable (%s); keeping raw OpenCV mp4v output.", exc)
        input_path.replace(output_path)
        return "mp4v"

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
        if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
            input_path.unlink(missing_ok=True)
            return "h264"
        logger.warning("ffmpeg transcode failed (rc=%s): %s", proc.returncode, proc.stderr[-400:])
    except Exception as exc:
        logger.warning("ffmpeg transcode error: %s", exc)

    if output_path.exists():
        output_path.unlink(missing_ok=True)
    input_path.replace(output_path)
    return "mp4v"


class HelmetDetector:
    """Thread-safe lazy YOLOv8 safety helmet detector with mtime hot-reloading."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model = None
        self._model_mtime: Optional[float] = None
        self._model_path: Optional[Path] = None
        self._load_error: Optional[str] = None
        self._device: str = "cpu"
        self._class_map: Dict[int, str] = {}
        self._raw_names: Dict[int, str] = {}
        self._mapped_helmet: List[str] = []
        self._mapped_no_helmet: List[str] = []
        self._unmapped: List[str] = []

    def _detect_device(self) -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _ensure_loaded(self) -> bool:
        settings = get_settings()
        target_path = settings.resolved_model_path

        with self._lock:
            if not target_path.is_file():
                self._model = None
                self._model_mtime = None
                self._model_path = target_path
                self._load_error = None
                self._raw_names = {}
                self._class_map = {}
                self._mapped_helmet = []
                self._mapped_no_helmet = []
                self._unmapped = []
                return False

            current_mtime = target_path.stat().st_mtime
            if (
                self._model is not None
                and self._model_path == target_path
                and self._model_mtime == current_mtime
            ):
                return True

            try:
                _ensure_ultralytics_config_dir()
                from ultralytics import YOLO

                self._device = self._detect_device()
                model = YOLO(str(target_path))
                raw_names = {int(k): str(v) for k, v in (model.names or {}).items()}
                class_map, mapped_h, mapped_nh, unmapped = map_class_names(raw_names)

                if not class_map:
                    self._model = None
                    self._model_mtime = current_mtime
                    self._model_path = target_path
                    self._raw_names = raw_names
                    self._class_map = {}
                    self._mapped_helmet = []
                    self._mapped_no_helmet = []
                    self._unmapped = unmapped
                    self._load_error = (
                        f"Model loaded from {settings.display_model_path}, but none of its classes "
                        f"({list(raw_names.values())}) match helmet/no-helmet labels. "
                        "Configure HELMET_CLASS_NAMES and NO_HELMET_CLASS_NAMES in backend/.env "
                        "or train a safety helmet dataset."
                    )
                    return False

                self._model = model
                self._model_mtime = current_mtime
                self._model_path = target_path
                self._raw_names = raw_names
                self._class_map = class_map
                self._mapped_helmet = mapped_h
                self._mapped_no_helmet = mapped_nh
                self._unmapped = unmapped
                self._load_error = None
                logger.info(
                    "Loaded YOLOv8 model from %s on %s | classes=%s",
                    target_path,
                    self._device,
                    raw_names,
                )
                return True
            except Exception as exc:
                self._model = None
                self._model_mtime = current_mtime
                self._model_path = target_path
                self._load_error = f"Failed to load YOLOv8 model: {exc}"
                logger.exception("Failed to load YOLOv8 weights at %s", target_path)
                return False

    def get_status(self) -> Dict[str, object]:
        settings = get_settings()
        configured = self._ensure_loaded()
        if configured:
            msg = f"YOLOv8 model loaded and ready on {self._device.upper()}."
            if self._unmapped:
                msg += f" Ignoring unmapped classes: {', '.join(self._unmapped)}."
        elif self._load_error:
            msg = self._load_error
        else:
            msg = (
                f"Trained YOLOv8 model weights not found at '{settings.display_model_path}'. "
                "Real detection is disabled until best.pt is configured. "
                "No simulated or random predictions are ever returned."
            )

        return {
            "model_configured": configured,
            "model_path": settings.display_model_path,
            "device": self._device,
            "class_names": {str(k): v for k, v in self._raw_names.items()},
            "mapped_helmet_classes": list(self._mapped_helmet),
            "mapped_no_helmet_classes": list(self._mapped_no_helmet),
            "unmapped_classes": list(self._unmapped),
            "load_error": self._load_error,
            "message": msg,
            "instructions": [] if configured else list(MODEL_SETUP_INSTRUCTIONS),
        }

    def predict_frame(self, frame_bgr: np.ndarray) -> List[RawDetection]:
        """Run YOLOv8 inference on a BGR OpenCV frame and return mapped detections."""
        settings = get_settings()
        if not self._ensure_loaded() or self._model is None:
            reason = (
                self._load_error
                or f"YOLOv8 model weights not found at '{settings.display_model_path}'. "
                "Please place your trained best.pt file there before running detection."
            )
            raise ModelNotConfiguredError(reason, settings.display_model_path)

        with self._lock:
            results = self._model.predict(
                source=frame_bgr,
                conf=settings.confidence_threshold,
                iou=settings.iou_threshold,
                device=self._device,
                verbose=False,
            )

        detections: List[RawDetection] = []
        if not results:
            return detections

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        for coords, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            canonical_label = self._class_map.get(int(cls_id))
            if canonical_label is None:
                continue
            x1, y1, x2, y2 = (float(c) for c in coords)
            detections.append(
                RawDetection(
                    label=canonical_label,
                    raw_class=self._raw_names.get(int(cls_id), str(cls_id)),
                    confidence=round(float(conf), 4),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections


class VehicleDetector:
    """Thread-safe lazy YOLOv8 COCO vehicle detector (Bicycle, Car, Motorcycle, Bus, Truck)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model = None
        self._model_mtime: Optional[float] = None
        self._model_path: Optional[Path] = None
        self._device: str = "cpu"
        self._load_error: Optional[str] = None

    def _detect_device(self) -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _ensure_loaded(self) -> bool:
        settings = get_settings()
        target_path = settings.resolved_vehicle_model_path

        with self._lock:
            if not target_path.is_file():
                self._model = None
                self._model_mtime = None
                self._model_path = target_path
                self._load_error = None
                return False

            current_mtime = target_path.stat().st_mtime
            if (
                self._model is not None
                and self._model_path == target_path
                and self._model_mtime == current_mtime
            ):
                return True

            try:
                _ensure_ultralytics_config_dir()
                from ultralytics import YOLO

                self._device = self._detect_device()
                self._model = YOLO(str(target_path))
                self._model_mtime = current_mtime
                self._model_path = target_path
                self._load_error = None
                logger.info("Loaded YOLOv8 vehicle model from %s on %s", target_path, self._device)
                return True
            except Exception as exc:
                self._model = None
                self._model_mtime = current_mtime
                self._model_path = target_path
                self._load_error = str(exc)
                logger.exception("Failed to load vehicle weights at %s", target_path)
                return False

    def get_status(self) -> Dict[str, object]:
        settings = get_settings()
        configured = self._ensure_loaded()
        return {
            "vehicle_model_configured": configured,
            "vehicle_model_path": settings.display_vehicle_model_path,
            "vehicle_classes": list(VEHICLE_COCO_CLASSES.values()),
            "vehicle_load_error": self._load_error,
        }

    def predict_frame(self, frame_bgr: np.ndarray) -> List[RawDetection]:
        """Return detected vehicles in BGR frame (empty list when weights are absent)."""
        if not self._ensure_loaded() or self._model is None:
            return []

        settings = get_settings()
        target_cls_ids = list(VEHICLE_COCO_CLASSES.keys())
        with self._lock:
            results = self._model.predict(
                source=frame_bgr,
                conf=settings.vehicle_confidence_threshold,
                iou=settings.iou_threshold,
                classes=target_cls_ids,
                device=self._device,
                verbose=False,
            )

        detections: List[RawDetection] = []
        if not results:
            return detections
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        for coords, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            label = VEHICLE_COCO_CLASSES.get(int(cls_id))
            if not label:
                continue
            x1, y1, x2, y2 = (float(c) for c in coords)
            detections.append(
                RawDetection(
                    label=label,
                    raw_class=label.lower(),
                    confidence=round(float(conf), 4),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections


helmet_detector = HelmetDetector()
vehicle_detector = VehicleDetector()
