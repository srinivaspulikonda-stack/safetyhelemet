"""YOLOv8 + OpenCV detection engine:
- Higher-accuracy Helmet / No Helmet detection (cross-class NMS, low-light CLAHE, configurable imgsz)
- Silent motorcycle localization (COCO class 3 ONLY — no vehicle bounding boxes drawn!)
- Clean bike license plate detection, enhancement, upscaling, and RapidOCR extraction for fine filing

IMPORTANT:
This engine NEVER fabricates or randomizes predictions or plate numbers.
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
    DEFAULT_HELMET_ALIASES,
    DEFAULT_NO_HELMET_ALIASES,
    LABEL_HELMET,
    LABEL_NO_HELMET,
    MODEL_SETUP_INSTRUCTIONS,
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
    label: str           # Canonical: "Helmet" | "No Helmet" | "Motorcycle" | "License Plate"
    raw_class: str       # Original class name from weights
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: Optional[int] = None


@dataclass
class ExtractedPlateEvidence:
    crop_bgr: np.ndarray
    plate_number: str
    confidence: float
    crop_source: str     # "plate_detector" | "bike_rear_crop"
    plate_box: Tuple[float, float, float, float]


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


def enhance_low_light_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Gently lift dim/backlit frames via LAB CLAHE while leaving well-lit images untouched."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    std_l = float(np.std(l_ch))
    if mean_l >= 105.0 and std_l >= 42.0:
        return frame_bgr
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _containment_ratio(inner: Tuple[float, float, float, float], outer: Tuple[float, float, float, float]) -> float:
    """Fraction of `inner` box area contained inside `outer` box."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    inner_area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / inner_area


def suppress_overlapping_detections(
    detections: List[RawDetection],
    iou_threshold: float = 0.45,
    containment_threshold: float = 0.72,
) -> List[RawDetection]:
    """Class-agnostic IoU + containment NMS preventing double/opposing boxes on one head."""
    if len(detections) <= 1:
        return detections
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[RawDetection] = []
    for det in ordered:
        box = (det.x1, det.y1, det.x2, det.y2)
        duplicate = False
        for k in kept:
            kbox = (k.x1, k.y1, k.x2, k.y2)
            if (
                compute_iou(box, kbox) >= iou_threshold
                or _containment_ratio(box, kbox) >= containment_threshold
                or _containment_ratio(kbox, box) >= containment_threshold
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def fuse_ensemble_detections(
    primary_dets: List[RawDetection],
    secondary_dets: List[RawDetection],
    *,
    iou_threshold: float = 0.40,
    helmet_min_conf: float = 0.50,
    no_helmet_min_conf: float = 0.32,
) -> List[RawDetection]:
    """Weighted Box Fusion (WBF) consensus across two YOLOv8 backbones.

    - Matching predictions from both models merge via confidence-weighted average
      and gain an agreement boost (capped at 0.99).
    - Single-model weak Helmet predictions (< helmet_min_conf) are filtered out to
      prevent false-green boxes on dark hair/shadows.
    """
    tagged: List[Tuple[int, RawDetection]] = [
        (0, d) for d in primary_dets
    ] + [
        (1, d) for d in secondary_dets
    ]
    if not tagged:
        return []

    tagged.sort(key=lambda item: item[1].confidence, reverse=True)
    clusters: List[List[Tuple[int, RawDetection]]] = []

    for model_id, det in tagged:
        box = (det.x1, det.y1, det.x2, det.y2)
        matched_cluster = None
        for cluster in clusters:
            ref = cluster[0][1]
            rbox = (ref.x1, ref.y1, ref.x2, ref.y2)
            if (
                compute_iou(box, rbox) >= iou_threshold
                or _containment_ratio(box, rbox) >= 0.72
                or _containment_ratio(rbox, box) >= 0.72
            ):
                matched_cluster = cluster
                break
        if matched_cluster is None:
            clusters.append([(model_id, det)])
        else:
            matched_cluster.append((model_id, det))

    fused: List[RawDetection] = []
    for cluster in clusters:
        # Sum confidence per class across models
        score_by_label: Dict[str, float] = {}
        models_by_label: Dict[str, set[int]] = {}
        for mid, det in cluster:
            score_by_label[det.label] = score_by_label.get(det.label, 0.0) + det.confidence
            models_by_label.setdefault(det.label, set()).add(mid)

        best_label = max(score_by_label.items(), key=lambda kv: kv[1])[0]
        winners = [det for _mid, det in cluster if det.label == best_label]
        total_w = sum(d.confidence for d in winners) or 1.0
        wx1 = sum(d.x1 * d.confidence for d in winners) / total_w
        wy1 = sum(d.y1 * d.confidence for d in winners) / total_w
        wx2 = sum(d.x2 * d.confidence for d in winners) / total_w
        wy2 = sum(d.y2 * d.confidence for d in winners) / total_w

        n_agreeing = len(models_by_label.get(best_label, set()))
        max_conf = max(d.confidence for d in winners)
        avg_conf = sum(d.confidence for d in winners) / len(winners)
        if n_agreeing >= 2:
            # Consensus agreement boost anchored near stronger detector
            final_conf = min(0.99, max(max_conf, avg_conf * 1.12) + 0.06)
        else:
            final_conf = max_conf

        min_required = helmet_min_conf if best_label == LABEL_HELMET else no_helmet_min_conf
        if final_conf < min_required:
            continue

        fused.append(
            RawDetection(
                label=best_label,
                raw_class=winners[0].raw_class,
                confidence=round(float(final_conf), 4),
                x1=wx1,
                y1=wy1,
                x2=wx2,
                y2=wy2,
            )
        )

    return suppress_overlapping_detections(fused, iou_threshold=0.45)


def draw_detections(
    frame: np.ndarray,
    detections: List[RawDetection],
    _vehicle_detections: Optional[List[RawDetection]] = None,
) -> np.ndarray:
    """Draw ONLY green (Helmet) and red (No Helmet) bounding boxes.

    Per requirement, vehicles are NOT indicated with bounding boxes on the frame.
    """
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    thickness = max(2, int(round(min(height, width) / 360)))
    font_scale = max(0.48, min(0.95, min(height, width) / 1100))
    font_thickness = max(1, thickness - 1)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        if det.label not in (LABEL_HELMET, LABEL_NO_HELMET):
            continue
        x1 = max(0, min(width - 1, int(round(det.x1))))
        y1 = max(0, min(height - 1, int(round(det.y1))))
        x2 = max(0, min(width - 1, int(round(det.x2))))
        y2 = max(0, min(height - 1, int(round(det.y2))))
        if x2 <= x1 or y2 <= y1:
            continue

        color = COLOR_HELMET_BGR if det.label == LABEL_HELMET else COLOR_NO_HELMET_BGR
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


def crop_region(
    frame: np.ndarray,
    box: Tuple[float, float, float, float],
    pad_ratio: float = 0.10,
) -> Optional[np.ndarray]:
    """Crop a padded bounding-box region safely clamped inside image dimensions."""
    height, width = frame.shape[:2]
    bx1, by1, bx2, by2 = box
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    x1 = max(0, int(round(bx1 - bw * pad_ratio)))
    y1 = max(0, int(round(by1 - bh * pad_ratio)))
    x2 = min(width, int(round(bx2 + bw * pad_ratio)))
    y2 = min(height, int(round(by2 + bh * pad_ratio)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return frame[y1:y2, x1:x2].copy()


def enhance_plate_image(crop_bgr: np.ndarray, min_width: int = 420) -> np.ndarray:
    """Upscale, denoise, balance contrast, and sharpen a bike license plate crop for fine filing."""
    h, w = crop_bgr.shape[:2]
    if w <= 0 or h <= 0:
        return crop_bgr

    out = crop_bgr
    if w < min_width:
        scale = min(4.0, min_width / float(w))
        new_w = max(w, int(round(w * scale)))
        new_h = max(h, int(round(h * scale)))
        out = cv2.resize(out, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # Edge-preserving denoise
    out = cv2.bilateralFilter(out, d=7, sigmaColor=45, sigmaSpace=45)

    # Adaptive contrast boost on luminance channel (preserves real plate colors like white/yellow/green)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
    l_ch = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # Subtle unsharp mask for crisp plate digits
    blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
    out = cv2.addWeighted(out, 1.45, blurred, -0.45, 0)
    return out


class PlateOCRReader:
    """Thread-safe lazy RapidOCR reader for extracting uppercase alphanumeric plate text."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine = None
        self._attempted = False

    def _ensure_engine(self):
        with self._lock:
            if self._attempted:
                return self._engine
            self._attempted = True
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
                logger.info("Initialized RapidOCR engine for bike number plate reading.")
            except Exception as exc:
                logger.warning("RapidOCR unavailable (%s); plate images will still be captured cleanly.", exc)
                self._engine = None
            return self._engine

    def is_available(self) -> bool:
        return self._ensure_engine() is not None

    def read_plate(self, enhanced_plate_bgr: np.ndarray) -> str:
        """Return cleaned uppercase alphanumeric plate string, or '' if unreadable."""
        engine = self._ensure_engine()
        if engine is None or enhanced_plate_bgr is None or enhanced_plate_bgr.size == 0:
            return ""
        try:
            with self._lock:
                results, _elapse = engine(enhanced_plate_bgr)
        except Exception as exc:
            logger.debug("OCR failed on plate crop: %s", exc)
            return ""

        if not results:
            return ""

        # Sort top-to-bottom, left-to-right for 2-line motorcycle number plates
        tokens: List[Tuple[float, float, str, float]] = []
        for entry in results:
            if len(entry) < 3:
                continue
            box_pts, raw_text, conf = entry[0], str(entry[1]), float(entry[2])
            if conf < 0.45:
                continue
            cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
            if not cleaned:
                continue
            avg_y = sum(pt[1] for pt in box_pts) / len(box_pts)
            avg_x = sum(pt[0] for pt in box_pts) / len(box_pts)
            tokens.append((avg_y, avg_x, cleaned, conf))

        if not tokens:
            return ""

        # Group vertically close tokens onto the same line
        tokens.sort(key=lambda t: (round(t[0] / 25.0), t[1]))
        combined = "".join(t[2] for t in tokens)
        if len(combined) < 4 or len(combined) > 15:
            return ""
        if not re.search(r"[0-9]", combined):
            return ""
        return combined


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
        helmet = 0
        no_helmet = 0
        for state in self.all_tracks.values():
            if state.majority_label == LABEL_NO_HELMET:
                no_helmet += 1
            else:
                helmet += 1
        return helmet + no_helmet, helmet, no_helmet


def transcode_to_h264(input_path: Path, output_path: Path) -> str:
    """Re-encode an OpenCV-written MP4 into browser-friendly H.264 MP4 via imageio-ffmpeg."""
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
    """Thread-safe lazy YOLOv8 safety helmet detector with accuracy tuning & hot-reload."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model = None
        self._model_mtime: Optional[float] = None
        self._model_path: Optional[Path] = None
        self._sec_model = None
        self._sec_mtime: Optional[float] = None
        self._sec_path: Optional[Path] = None
        self._sec_class_map: Dict[int, str] = {}
        self._sec_raw_names: Dict[int, str] = {}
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
                        f"({list(raw_names.values())}) match helmet/no-helmet labels."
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
                    "Loaded YOLOv8 helmet model from %s on %s | classes=%s",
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

    def _ensure_secondary_loaded(self) -> bool:
        settings = get_settings()
        sec_path = settings.resolved_secondary_model_path
        if not sec_path.is_file() or sec_path == settings.resolved_model_path:
            self._sec_model = None
            self._sec_mtime = None
            self._sec_path = sec_path
            self._sec_class_map = {}
            self._sec_raw_names = {}
            return False

        current_mtime = sec_path.stat().st_mtime
        if self._sec_model is not None and self._sec_path == sec_path and self._sec_mtime == current_mtime:
            return True

        try:
            _ensure_ultralytics_config_dir()
            from ultralytics import YOLO

            model = YOLO(str(sec_path))
            raw_names = {int(k): str(v) for k, v in (model.names or {}).items()}
            class_map, _mh, _mnh, _un = map_class_names(raw_names)
            if not class_map:
                self._sec_model = None
                return False
            self._sec_model = model
            self._sec_mtime = current_mtime
            self._sec_path = sec_path
            self._sec_raw_names = raw_names
            self._sec_class_map = class_map
            logger.info("Loaded secondary rider helmet model from %s | classes=%s", sec_path, raw_names)
            return True
        except Exception as exc:
            logger.warning("Secondary helmet model unavailable (%s): %s", sec_path, exc)
            self._sec_model = None
            return False

    def _run_model(
        self,
        model,
        class_map: Dict[int, str],
        raw_names: Dict[int, str],
        prepared_bgr: np.ndarray,
        *,
        conf: float,
        iou: float,
        imgsz: int,
    ) -> List[RawDetection]:
        results = model.predict(
            source=prepared_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            agnostic_nms=True,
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
        for coords, c_val, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            canonical = class_map.get(int(cls_id))
            if canonical is None:
                continue
            x1, y1, x2, y2 = (float(c) for c in coords)
            detections.append(
                RawDetection(
                    label=canonical,
                    raw_class=raw_names.get(int(cls_id), str(cls_id)),
                    confidence=round(float(c_val), 4),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections

    def get_status(self) -> Dict[str, object]:
        settings = get_settings()
        configured = self._ensure_loaded()
        sec_ready = self._ensure_secondary_loaded() if configured else False
        if configured:
            msg = f"YOLOv8n + YOLOv8s WBF consensus ensemble ready on {self._device.upper()}." if sec_ready else f"YOLOv8 model loaded and ready on {self._device.upper()}."
            if self._unmapped:
                msg += f" Ignoring unmapped classes: {', '.join(self._unmapped)}."
        elif self._load_error:
            msg = self._load_error
        else:
            msg = (
                f"Trained YOLOv8 model weights not found at '{settings.display_model_path}'. "
                "Real detection is disabled until best.pt is configured."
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

    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        imgsz: Optional[int] = None,
    ) -> List[RawDetection]:
        """Run dual-model YOLOv8 ensemble (close-up/site + rider models) with overlap NMS."""
        settings = get_settings()
        if not self._ensure_loaded() or self._model is None:
            reason = (
                self._load_error
                or f"YOLOv8 model weights not found at '{settings.display_model_path}'. "
                "Please place your trained best.pt file there before running detection."
            )
            raise ModelNotConfiguredError(reason, settings.display_model_path)

        prepared = enhance_low_light_frame(frame_bgr)
        target_imgsz = int(imgsz or settings.helmet_imgsz_live)
        has_secondary = self._ensure_secondary_loaded()

        with self._lock:
            primary_dets = self._run_model(
                self._model,
                self._class_map,
                self._raw_names,
                prepared,
                conf=settings.confidence_threshold,
                iou=settings.iou_threshold,
                imgsz=target_imgsz,
            )
            secondary_dets: List[RawDetection] = []
            if has_secondary and self._sec_model is not None:
                secondary_dets = self._run_model(
                    self._sec_model,
                    self._sec_class_map,
                    self._sec_raw_names,
                    prepared,
                    conf=settings.confidence_threshold,
                    iou=settings.iou_threshold,
                    imgsz=target_imgsz,
                )

        return fuse_ensemble_detections(
            primary_dets,
            secondary_dets,
            iou_threshold=0.40,
            helmet_min_conf=settings.helmet_min_confidence,
            no_helmet_min_conf=settings.no_helmet_min_confidence,
        )


class VehicleDetector:
    """Silent motorcycle-only locator (COCO class 3: motorcycle). Never draws vehicle boxes."""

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
                logger.info("Loaded silent motorcycle locator from %s on %s", target_path, self._device)
                return True
            except Exception as exc:
                self._model = None
                self._model_mtime = current_mtime
                self._model_path = target_path
                self._load_error = str(exc)
                logger.exception("Failed to load motorcycle model at %s", target_path)
                return False

    def get_status(self) -> Dict[str, object]:
        settings = get_settings()
        configured = self._ensure_loaded()
        return {
            "vehicle_model_configured": configured,
            "vehicle_model_path": settings.display_vehicle_model_path,
            "vehicle_classes": ["Motorcycle"],
            "vehicle_load_error": self._load_error,
        }

    def predict_frame(self, frame_bgr: np.ndarray) -> List[RawDetection]:
        """Silently detect ONLY motorcycles (COCO class 3) to scope number-plate capture."""
        if not self._ensure_loaded() or self._model is None:
            return []

        settings = get_settings()
        with self._lock:
            results = self._model.predict(
                source=frame_bgr,
                conf=settings.vehicle_confidence_threshold,
                iou=settings.iou_threshold,
                classes=[3],  # STRICTLY motorcycle / bike only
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
        for coords, conf in zip(xyxy_arr, conf_arr):
            x1, y1, x2, y2 = (float(c) for c in coords)
            detections.append(
                RawDetection(
                    label="Motorcycle",
                    raw_class="motorcycle",
                    confidence=round(float(conf), 4),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections


class LicensePlateDetector:
    """Dedicated YOLOv8 bike license plate detector (backend/models/plate_detector.pt)."""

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
        target_path = settings.resolved_plate_model_path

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
                logger.info("Loaded YOLOv8 license plate detector from %s on %s", target_path, self._device)
                return True
            except Exception as exc:
                self._model = None
                self._model_mtime = current_mtime
                self._model_path = target_path
                self._load_error = str(exc)
                logger.exception("Failed to load license plate weights at %s", target_path)
                return False

    def get_status(self) -> Dict[str, object]:
        settings = get_settings()
        configured = self._ensure_loaded()
        return {
            "plate_model_configured": configured,
            "plate_model_path": settings.display_plate_model_path,
            "plate_load_error": self._load_error,
        }

    def predict_region(self, region_bgr: np.ndarray) -> List[RawDetection]:
        if not self._ensure_loaded() or self._model is None or region_bgr is None or region_bgr.size == 0:
            return []

        settings = get_settings()
        with self._lock:
            results = self._model.predict(
                source=region_bgr,
                conf=settings.plate_confidence_threshold,
                iou=0.45,
                device=self._device,
                verbose=False,
            )

        dets: List[RawDetection] = []
        if not results:
            return dets
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return dets

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        for coords, conf in zip(xyxy_arr, conf_arr):
            x1, y1, x2, y2 = (float(c) for c in coords)
            dets.append(
                RawDetection(
                    label="License Plate",
                    raw_class="license_plate",
                    confidence=round(float(conf), 4),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return sorted(dets, key=lambda d: d.confidence, reverse=True)


def extract_bike_plate_evidence(
    frame_bgr: np.ndarray,
    bike_dets: List[RawDetection],
    *,
    has_violation: bool,
) -> List[ExtractedPlateEvidence]:
    """Locate bike license plates cleanly, enhance for sharpness, and read text with RapidOCR.

    Strategy:
      1. For each detected motorcycle, crop with small margin and run plate_detector.pt inside it.
      2. If no plate is localized on a bike (e.g. blurred/distant), save the lower-rear bike region
         honestly tagged as 'bike_rear_crop' for manual officer review.
      3. If no motorcycle body was detected but a violation occurred (e.g. tight close-up photo),
         run plate_detector.pt on the full frame and capture any detected plate.
    """
    evidence: List[ExtractedPlateEvidence] = []
    h, w = frame_bgr.shape[:2]

    if bike_dets:
        for bdet in bike_dets:
            bw = max(1.0, bdet.x2 - bdet.x1)
            bh = max(1.0, bdet.y2 - bdet.y1)
            bx1 = max(0, int(round(bdet.x1 - bw * 0.08)))
            by1 = max(0, int(round(bdet.y1 - bh * 0.05)))
            bx2 = min(w, int(round(bdet.x2 + bw * 0.08)))
            by2 = min(h, int(round(bdet.y2 + bh * 0.08)))
            bike_crop = frame_bgr[by1:by2, bx1:bx2]
            if bike_crop.size == 0:
                continue

            plate_hits = plate_detector.predict_region(bike_crop)
            if plate_hits:
                best = plate_hits[0]
                abs_box = (bx1 + best.x1, by1 + best.y1, bx1 + best.x2, by1 + best.y2)
                raw_plate = crop_region(frame_bgr, abs_box, pad_ratio=0.14)
                if raw_plate is not None:
                    enhanced = enhance_plate_image(raw_plate, min_width=420)
                    plate_text = plate_ocr.read_plate(enhanced)
                    evidence.append(
                        ExtractedPlateEvidence(
                            crop_bgr=enhanced,
                            plate_number=plate_text,
                            confidence=best.confidence,
                            crop_source="plate_detector",
                            plate_box=abs_box,
                        )
                    )
            else:
                # Honest fallback: lower-rear section of the motorcycle where the plate mounts
                rear_box = (
                    bdet.x1 + bw * 0.05,
                    bdet.y1 + bh * 0.40,
                    bdet.x2 - bw * 0.05,
                    bdet.y2,
                )
                raw_rear = crop_region(frame_bgr, rear_box, pad_ratio=0.06)
                if raw_rear is not None:
                    enhanced = enhance_plate_image(raw_rear, min_width=420)
                    plate_text = plate_ocr.read_plate(enhanced)
                    evidence.append(
                        ExtractedPlateEvidence(
                            crop_bgr=enhanced,
                            plate_number=plate_text,
                            confidence=bdet.confidence,
                            crop_source="bike_rear_crop",
                            plate_box=rear_box,
                        )
                    )
    elif has_violation:
        # Tight shot where bike body wasn't fully visible, run plate detector directly on full frame
        full_hits = plate_detector.predict_region(frame_bgr)
        for pdet in full_hits[:3]:
            abs_box = (pdet.x1, pdet.y1, pdet.x2, pdet.y2)
            raw_plate = crop_region(frame_bgr, abs_box, pad_ratio=0.14)
            if raw_plate is not None:
                enhanced = enhance_plate_image(raw_plate, min_width=420)
                plate_text = plate_ocr.read_plate(enhanced)
                evidence.append(
                    ExtractedPlateEvidence(
                        crop_bgr=enhanced,
                        plate_number=plate_text,
                        confidence=pdet.confidence,
                        crop_source="plate_detector",
                        plate_box=abs_box,
                    )
                )

    return evidence


helmet_detector = HelmetDetector()
vehicle_detector = VehicleDetector()
plate_detector = LicensePlateDetector()
plate_ocr = PlateOCRReader()
