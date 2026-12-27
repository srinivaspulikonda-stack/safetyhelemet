"""YOLOv8 / YOLO11 + OpenCV detection engine for SAFETRONIX:
- Three-state classification: Helmet | No Helmet | Uncertain
- Safe conflict detection (opposing overlapping predictions -> Uncertain)
- Honest optional WBF ensemble (no artificial confidence inflation)
- Pure-NumPy ByteTrack-style two-stage tracker with velocity prediction & safe sliding-window voting
  (no unsafe tie-to-Helmet fallback; independent per-worker history; time/frame vote decay)
- Modular optional motorcycle & license-plate capture with non-blocking OCR status

IMPORTANT:
This engine NEVER fabricates or randomizes predictions or plate numbers.
"""

from collections import deque
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.config import BACKEND_DIR, get_settings
from app.core.constants import (
    COLOR_HELMET_BGR,
    COLOR_NO_HELMET_BGR,
    COLOR_UNCERTAIN_BGR,
    DEFAULT_HELMET_ALIASES,
    DEFAULT_NO_HELMET_ALIASES,
    LABEL_HELMET,
    LABEL_NO_HELMET,
    LABEL_UNCERTAIN,
    MODEL_SETUP_INSTRUCTIONS,
    TRACKER_BYTETRACK,
    TRACKER_IOU,
)

logger = logging.getLogger(__name__)


class ModelNotConfiguredError(RuntimeError):
    """Raised when the trained YOLO weights file (best.pt) is missing or invalid."""

    def __init__(self, message: str, model_path: str) -> None:
        super().__init__(message)
        self.message = message
        self.model_path = model_path


@dataclass
class RawDetection:
    label: str           # Canonical: "Helmet" | "No Helmet" | "Uncertain" | "Motorcycle" | "License Plate"
    raw_class: str       # Original class name from weights
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: Optional[int] = None
    raw_label: Optional[str] = None
    conflict: bool = False
    vote_count: int = 1
    track_state: Optional[str] = None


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
    """Safety Compliance (%) = (Confirmed Helmet Workers / Total Workers Detected) * 100.

    Uncertain workers remain in total_workers so insufficient evidence never inflates compliance.
    """
    if total_workers <= 0:
        return 0.0
    return round((helmet_count / total_workers) * 100.0, 2)


def enhance_low_light_frame(
    frame_bgr: np.ndarray,
    *,
    mean_threshold: float = 95.0,
    std_threshold: float = 35.0,
) -> np.ndarray:
    """Gently lift dim/low-contrast frames via LAB CLAHE while leaving normal scenes untouched."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    # Fast luminance estimate from grayscale before allocating LAB conversion
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_l = float(np.mean(gray))
    std_l = float(np.std(gray))
    if mean_l >= mean_threshold and std_l >= std_threshold:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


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


def _containment_ratio(
    inner: Tuple[float, float, float, float],
    outer: Tuple[float, float, float, float],
) -> float:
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


def _boxes_overlap(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
    iou_threshold: float,
    containment_threshold: float,
) -> bool:
    return (
        compute_iou(box_a, box_b) >= iou_threshold
        or _containment_ratio(box_a, box_b) >= containment_threshold
        or _containment_ratio(box_b, box_a) >= containment_threshold
    )


def classify_single_detection(
    det: RawDetection,
    *,
    helmet_min_conf: float,
    no_helmet_min_conf: float,
    uncertain_min_conf: float,
) -> Optional[RawDetection]:
    """Apply asymmetric per-class confirmation thresholds with an explicit Uncertain state.

    - Detections meeting their class threshold keep Helmet or No Helmet.
    - Borderline detections (>= uncertain_min_conf) or conflicted detections become Uncertain.
    - Very weak noise (< uncertain_min_conf) is dropped.
    """
    raw_lbl = det.raw_label or det.label
    if det.label not in (LABEL_HELMET, LABEL_NO_HELMET, LABEL_UNCERTAIN):
        return det

    if det.conflict or det.label == LABEL_UNCERTAIN:
        if det.confidence < uncertain_min_conf:
            return None
        return RawDetection(
            label=LABEL_UNCERTAIN,
            raw_class=det.raw_class,
            confidence=det.confidence,
            x1=det.x1,
            y1=det.y1,
            x2=det.x2,
            y2=det.y2,
            track_id=det.track_id,
            raw_label=raw_lbl,
            conflict=det.conflict,
            vote_count=det.vote_count,
            track_state=det.track_state,
        )

    min_required = helmet_min_conf if det.label == LABEL_HELMET else no_helmet_min_conf
    if det.confidence >= min_required:
        final_label = det.label
    elif det.confidence >= uncertain_min_conf:
        final_label = LABEL_UNCERTAIN
    else:
        return None

    return RawDetection(
        label=final_label,
        raw_class=det.raw_class,
        confidence=det.confidence,
        x1=det.x1,
        y1=det.y1,
        x2=det.x2,
        y2=det.y2,
        track_id=det.track_id,
        raw_label=raw_lbl,
        conflict=det.conflict,
        vote_count=det.vote_count,
        track_state=det.track_state,
    )


def resolve_overlapping_detections(
    detections: List[RawDetection],
    *,
    iou_threshold: float = 0.45,
    containment_threshold: float = 0.72,
    conflict_margin: Optional[float] = None,
) -> List[RawDetection]:
    """Deduplicate overlapping boxes and mark close opposing Helmet/No-Helmet clashes as Uncertain."""
    if len(detections) <= 1:
        return list(detections)

    margin = (
        float(get_settings().classification_conflict_margin)
        if conflict_margin is None
        else float(conflict_margin)
    )
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    clusters: List[List[RawDetection]] = []

    for det in ordered:
        box = (det.x1, det.y1, det.x2, det.y2)
        matched: Optional[List[RawDetection]] = None
        for cluster in clusters:
            ref = cluster[0]
            if _boxes_overlap(box, (ref.x1, ref.y1, ref.x2, ref.y2), iou_threshold, containment_threshold):
                matched = cluster
                break
        if matched is None:
            clusters.append([det])
        else:
            matched.append(det)

    resolved: List[RawDetection] = []
    for cluster in clusters:
        best = cluster[0]
        if best.label not in (LABEL_HELMET, LABEL_NO_HELMET, LABEL_UNCERTAIN):
            resolved.append(best)
            continue

        helmet_confs = [d.confidence for d in cluster if d.label == LABEL_HELMET]
        no_helmet_confs = [d.confidence for d in cluster if d.label == LABEL_NO_HELMET]
        has_conflict = False
        if helmet_confs and no_helmet_confs:
            if abs(max(helmet_confs) - max(no_helmet_confs)) < margin:
                has_conflict = True

        if has_conflict or best.conflict:
            resolved.append(
                RawDetection(
                    label=LABEL_UNCERTAIN,
                    raw_class=best.raw_class,
                    confidence=round(float(best.confidence), 4),
                    x1=best.x1,
                    y1=best.y1,
                    x2=best.x2,
                    y2=best.y2,
                    track_id=best.track_id,
                    raw_label=best.raw_label or best.label,
                    conflict=True,
                )
            )
        else:
            resolved.append(best)

    return resolved


def suppress_overlapping_detections(
    detections: List[RawDetection],
    iou_threshold: float = 0.45,
    containment_threshold: float = 0.72,
    conflict_margin: Optional[float] = None,
) -> List[RawDetection]:
    """Backward-compatible alias for resolve_overlapping_detections."""
    return resolve_overlapping_detections(
        detections,
        iou_threshold=iou_threshold,
        containment_threshold=containment_threshold,
        conflict_margin=conflict_margin,
    )


def fuse_ensemble_detections(
    primary_dets: List[RawDetection],
    secondary_dets: List[RawDetection],
    *,
    iou_threshold: float = 0.40,
    helmet_min_conf: float = 0.55,
    no_helmet_min_conf: float = 0.40,
    uncertain_min_conf: float = 0.28,
    conflict_margin: float = 0.15,
    keep_low_conf_for_tracking: bool = False,
) -> List[RawDetection]:
    """Honest Weighted Box Fusion (WBF) across one or two YOLO models.

    Key safety properties:
    - Does NOT artificially inflate confidence scores on agreement.
    - When Helmet and No Helmet predictions overlap with confidence gap < conflict_margin,
      emits Uncertain instead of guessing a class.
    - Borderline predictions (>= uncertain_min_conf and < class threshold) become Uncertain.
    """
    tagged: List[Tuple[int, RawDetection]] = [(0, d) for d in primary_dets] + [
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
            if _boxes_overlap(box, rbox, iou_threshold, 0.72):
                matched_cluster = cluster
                break
        if matched_cluster is None:
            clusters.append([(model_id, det)])
        else:
            matched_cluster.append((model_id, det))

    fused: List[RawDetection] = []
    for cluster in clusters:
        max_by_label: Dict[str, float] = {}
        dets_by_label: Dict[str, List[RawDetection]] = {}
        for _mid, det in cluster:
            dets_by_label.setdefault(det.label, []).append(det)
            if det.confidence > max_by_label.get(det.label, -1.0):
                max_by_label[det.label] = det.confidence

        h_max = max_by_label.get(LABEL_HELMET, -1.0)
        nh_max = max_by_label.get(LABEL_NO_HELMET, -1.0)
        is_conflict = (h_max >= 0.0 and nh_max >= 0.0 and abs(h_max - nh_max) < conflict_margin)

        if is_conflict:
            all_dets = [d for _m, d in cluster]
            top = max(all_dets, key=lambda d: d.confidence)
            total_w = sum(d.confidence for d in all_dets) or 1.0
            wx1 = sum(d.x1 * d.confidence for d in all_dets) / total_w
            wy1 = sum(d.y1 * d.confidence for d in all_dets) / total_w
            wx2 = sum(d.x2 * d.confidence for d in all_dets) / total_w
            wy2 = sum(d.y2 * d.confidence for d in all_dets) / total_w
            candidate = RawDetection(
                label=LABEL_UNCERTAIN,
                raw_class=top.raw_class,
                confidence=round(float(top.confidence), 4),
                x1=wx1,
                y1=wy1,
                x2=wx2,
                y2=wy2,
                raw_label=top.label,
                conflict=True,
            )
        else:
            # Prefer class with highest single-model confidence (ties cannot happen here because conflict caught them)
            best_label = max(max_by_label.items(), key=lambda kv: kv[1])[0]
            winners = dets_by_label[best_label]
            total_w = sum(d.confidence for d in winners) or 1.0
            wx1 = sum(d.x1 * d.confidence for d in winners) / total_w
            wy1 = sum(d.y1 * d.confidence for d in winners) / total_w
            wx2 = sum(d.x2 * d.confidence for d in winners) / total_w
            wy2 = sum(d.y2 * d.confidence for d in winners) / total_w
            # Honest confidence: arithmetic mean when multiple detections agree, never inflated
            honest_conf = sum(d.confidence for d in winners) / len(winners)
            candidate = RawDetection(
                label=best_label,
                raw_class=winners[0].raw_class,
                confidence=round(float(honest_conf), 4),
                x1=wx1,
                y1=wy1,
                x2=wx2,
                y2=wy2,
                raw_label=best_label,
                conflict=False,
            )

        classified = classify_single_detection(
            candidate,
            helmet_min_conf=helmet_min_conf,
            no_helmet_min_conf=no_helmet_min_conf,
            uncertain_min_conf=uncertain_min_conf,
        )
        if classified is not None:
            fused.append(classified)
        elif keep_low_conf_for_tracking:
            # Retain as low-conf Uncertain only so ByteTrack stage-2 can hold an existing track
            fused.append(
                RawDetection(
                    label=LABEL_UNCERTAIN,
                    raw_class=candidate.raw_class,
                    confidence=candidate.confidence,
                    x1=candidate.x1,
                    y1=candidate.y1,
                    x2=candidate.x2,
                    y2=candidate.y2,
                    raw_label=candidate.raw_label or candidate.label,
                    conflict=candidate.conflict,
                )
            )

    return resolve_overlapping_detections(
        fused,
        iou_threshold=0.45,
        conflict_margin=conflict_margin,
    )


def draw_detections(
    frame: np.ndarray,
    detections: List[RawDetection],
    _vehicle_detections: Optional[List[RawDetection]] = None,
) -> np.ndarray:
    """Draw GREEN (Helmet), RED (No Helmet), and YELLOW (Uncertain) bounding boxes.

    Vehicles are intentionally NOT indicated with bounding boxes on the frame.
    """
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    thickness = max(2, int(round(min(height, width) / 360)))
    font_scale = max(0.48, min(0.95, min(height, width) / 1100))
    font_thickness = max(1, thickness - 1)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        if det.label not in (LABEL_HELMET, LABEL_NO_HELMET, LABEL_UNCERTAIN):
            continue
        x1 = max(0, min(width - 1, int(round(det.x1))))
        y1 = max(0, min(height - 1, int(round(det.y1))))
        x2 = max(0, min(width - 1, int(round(det.x2))))
        y2 = max(0, min(height - 1, int(round(det.y2))))
        if x2 <= x1 or y2 <= y1:
            continue

        if det.label == LABEL_HELMET:
            color = COLOR_HELMET_BGR
            text_color = (255, 255, 255)
        elif det.label == LABEL_NO_HELMET:
            color = COLOR_NO_HELMET_BGR
            text_color = (255, 255, 255)
        else:
            color = COLOR_UNCERTAIN_BGR
            text_color = (30, 30, 30)  # Dark text for contrast on yellow

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        caption = f"{det.label} {det.confidence * 100:.1f}%"
        if det.label == LABEL_UNCERTAIN:
            if det.conflict:
                caption = f"Uncertain (conflict) {det.confidence * 100:.1f}%"
            elif det.track_state == "tentative":
                caption = f"Uncertain (confirming) {det.confidence * 100:.1f}%"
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
        cv2.putText(annotated, caption, text_org, font, font_scale, text_color, font_thickness, cv2.LINE_AA)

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

    out = cv2.bilateralFilter(out, d=7, sigmaColor=45, sigmaSpace=45)

    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
    l_ch = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
    out = cv2.addWeighted(out, 1.45, blurred, -0.45, 0)
    return out


class PlateOCRReader:
    """Thread-safe lazy RapidOCR reader with non-blocking status reporting."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine = None
        self._attempted = False
        self._error: Optional[str] = None

    def _ensure_engine(self):
        with self._lock:
            if self._attempted:
                return self._engine
            self._attempted = True
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
                self._error = None
                logger.info("Initialized RapidOCR engine for bike number plate reading.")
            except Exception as exc:
                self._error = str(exc)
                logger.warning("RapidOCR unavailable (%s); plate images will still be captured cleanly.", exc)
                self._engine = None
            return self._engine

    def get_status(self, *, probe: bool = False) -> Dict[str, object]:
        """Return OCR status without stalling status probes unless explicitly requested."""
        if probe and not self._attempted:
            self._ensure_engine()
        with self._lock:
            if not self._attempted:
                import importlib.util

                pkg_present = importlib.util.find_spec("rapidocr_onnxruntime") is not None
                return {
                    "available": pkg_present,
                    "status": "ready_lazy" if pkg_present else "unavailable",
                    "error": None if pkg_present else "rapidocr_onnxruntime package not installed.",
                }
            if self._engine is not None:
                return {"available": True, "status": "ready", "error": None}
            return {"available": False, "status": "unavailable", "error": self._error or "OCR initialization failed."}

    def is_available(self, *, lazy_init: bool = False) -> bool:
        if lazy_init:
            return self._ensure_engine() is not None
        return bool(self.get_status(probe=False)["available"])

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

        tokens.sort(key=lambda t: (round(t[0] / 25.0), t[1]))
        combined = "".join(t[2] for t in tokens)
        if len(combined) < 4 or len(combined) > 15:
            return ""
        if not re.search(r"[0-9]", combined):
            return ""
        return combined


@dataclass
class _TrackState:
    """Independent per-worker tracking and safe sliding-window voting state."""

    track_id: int
    box: Tuple[float, float, float, float]
    label: str
    last_seen_frame: int
    last_seen_ts: float
    observations: Deque[Tuple[int, float, str, float]] = field(default_factory=deque)
    velocity: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (dcx, dcy, dw, dh) per frame
    status: str = "tentative"  # "tentative" | "active" | "lost"
    no_helmet_streak: int = 0
    hits: int = 0
    min_observations: int = 2
    min_vote_ratio: float = 0.60
    confirm_margin: float = 0.15
    vote_window: int = 7
    vote_decay_seconds: float = 5.0

    def predict_box(self, frames_elapsed: int = 1) -> Tuple[float, float, float, float]:
        """Predict next box location using dampened linear velocity."""
        if frames_elapsed <= 0:
            return self.box
        step = min(float(frames_elapsed), 5.0) * 0.65
        x1, y1, x2, y2 = self.box
        cx = (x1 + x2) * 0.5 + self.velocity[0] * step
        cy = (y1 + y2) * 0.5 + self.velocity[1] * step
        w = max(4.0, (x2 - x1) + self.velocity[2] * step)
        h = max(4.0, (y2 - y1) + self.velocity[3] * step)
        return (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)

    def update_box(self, det_box: Tuple[float, float, float, float], frame_gap: int, alpha: float) -> None:
        ox1, oy1, ox2, oy2 = self.box
        nx1, ny1, nx2, ny2 = det_box
        dt = float(max(1, frame_gap))
        ocx, ocy = (ox1 + ox2) * 0.5, (oy1 + oy2) * 0.5
        ow, oh = ox2 - ox1, oy2 - oy1
        ncx, ncy = (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5
        nw, nh = nx2 - nx1, ny2 - ny1

        # Smooth velocity estimate (avoids wild jumps on noisy frames)
        v_alpha = 0.35
        self.velocity = (
            (1.0 - v_alpha) * self.velocity[0] + v_alpha * ((ncx - ocx) / dt),
            (1.0 - v_alpha) * self.velocity[1] + v_alpha * ((ncy - ocy) / dt),
            (1.0 - v_alpha) * self.velocity[2] + v_alpha * ((nw - ow) / dt),
            (1.0 - v_alpha) * self.velocity[3] + v_alpha * ((nh - oh) / dt),
        )
        # Smooth box position to reduce visual jitter
        self.box = (
            alpha * nx1 + (1.0 - alpha) * ox1,
            alpha * ny1 + (1.0 - alpha) * oy1,
            alpha * nx2 + (1.0 - alpha) * ox2,
            alpha * ny2 + (1.0 - alpha) * oy2,
        )

    def prune_votes(self, now_ts: float) -> None:
        """Age out stale votes and bound sliding window length."""
        if self.vote_decay_seconds > 0:
            while self.observations and (now_ts - self.observations[0][1]) > self.vote_decay_seconds:
                self.observations.popleft()
        while len(self.observations) > self.vote_window:
            self.observations.popleft()

    def record_observation(
        self,
        frame_idx: int,
        now_ts: float,
        obs_label: str,
        confidence: float,
        *,
        is_confirmed_vote: bool = True,
    ) -> None:
        self.prune_votes(now_ts)
        # Do not let very low-confidence recovery boxes override real votes
        if is_confirmed_vote:
            normalized = obs_label if obs_label in (LABEL_HELMET, LABEL_NO_HELMET) else LABEL_UNCERTAIN
            self.observations.append((frame_idx, now_ts, normalized, max(0.05, float(confidence))))
            self.prune_votes(now_ts)
            if normalized == LABEL_NO_HELMET:
                self.no_helmet_streak += 1
            else:
                self.no_helmet_streak = 0
        self.hits += 1
        self.last_seen_frame = frame_idx
        self.last_seen_ts = now_ts
        self.status = "active" if self.hits >= self.min_observations else "tentative"
        self.label = self.stable_label()

    @property
    def helmet_votes(self) -> int:
        return sum(1 for _f, _t, lbl, _c in self.observations if lbl == LABEL_HELMET)

    @property
    def no_helmet_votes(self) -> int:
        return sum(1 for _f, _t, lbl, _c in self.observations if lbl == LABEL_NO_HELMET)

    @property
    def uncertain_votes(self) -> int:
        return sum(1 for _f, _t, lbl, _c in self.observations if lbl == LABEL_UNCERTAIN)

    def vote_weights(self) -> Tuple[float, float, float]:
        h_w = sum(c for _f, _t, lbl, c in self.observations if lbl == LABEL_HELMET)
        nh_w = sum(c for _f, _t, lbl, c in self.observations if lbl == LABEL_NO_HELMET)
        u_w = sum(c for _f, _t, lbl, c in self.observations if lbl == LABEL_UNCERTAIN)
        return h_w, nh_w, u_w

    def stable_label(self) -> str:
        """Compute stabilized 3-state classification. Ties and insufficient evidence ALWAYS return Uncertain."""
        if len(self.observations) < self.min_observations:
            return LABEL_UNCERTAIN

        h_w, nh_w, u_w = self.vote_weights()
        total_w = h_w + nh_w + u_w
        if total_w <= 0.0:
            return LABEL_UNCERTAIN

        # Explicit safe tie rule: equal vote weights MUST be Uncertain, never Helmet
        if abs(h_w - nh_w) <= 1e-9:
            return LABEL_UNCERTAIN

        # Also guard raw count equality when weights are within margin
        leader_label = LABEL_HELMET if h_w > nh_w else LABEL_NO_HELMET
        leader_w = max(h_w, nh_w)
        leader_share = leader_w / total_w
        margin = abs(h_w - nh_w) / total_w

        if leader_share >= self.min_vote_ratio and margin >= self.confirm_margin:
            return leader_label
        return LABEL_UNCERTAIN

    @property
    def majority_label(self) -> str:
        """Safe majority label delegating to stable_label (never defaults ties to Helmet)."""
        return self.stable_label()


def _match_boxes_by_iou(
    track_ids: List[int],
    track_boxes: Dict[int, Tuple[float, float, float, float]],
    det_indices: List[int],
    detections: List[RawDetection],
    iou_threshold: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Highest-IoU-first bipartite greedy matching."""
    pairs: List[Tuple[float, int, int]] = []
    for tid in track_ids:
        tbox = track_boxes[tid]
        for di in det_indices:
            det = detections[di]
            score = compute_iou(tbox, (det.x1, det.y1, det.x2, det.y2))
            if score >= iou_threshold:
                pairs.append((score, tid, di))

    pairs.sort(key=lambda item: item[0], reverse=True)
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()
    matches: List[Tuple[int, int]] = []

    for _score, tid, di in pairs:
        if tid in matched_tracks or di in matched_dets:
            continue
        matched_tracks.add(tid)
        matched_dets.add(di)
        matches.append((tid, di))

    unmatched_tracks = [tid for tid in track_ids if tid not in matched_tracks]
    unmatched_dets = [di for di in det_indices if di not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets


class ByteTrackLite:
    """Zero-dependency pure-NumPy ByteTrack-style two-stage tracker with safe voting.

    Stage 1 matches active/lost tracks against high-confidence detections.
    Stage 2 matches remaining active tracks against low-confidence detections to survive
    temporary occlusion or blur without spawning duplicate worker IDs.
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.30,
        high_conf_threshold: float = 0.45,
        low_conf_threshold: float = 0.20,
        uncertain_min_conf: float = 0.28,
        max_age_frames: int = 30,
        max_age_seconds: Optional[float] = None,
        vote_window: int = 7,
        vote_decay_seconds: float = 5.0,
        min_observations: int = 2,
        min_vote_ratio: float = 0.60,
        confirm_margin: float = 0.15,
        smoothing_alpha: float = 0.70,
        max_stored_tracks: int = 1000,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.high_conf_threshold = high_conf_threshold
        self.low_conf_threshold = low_conf_threshold
        self.uncertain_min_conf = uncertain_min_conf
        self.max_age_frames = max_age_frames
        self.max_age_seconds = max_age_seconds
        self.vote_window = vote_window
        self.vote_decay_seconds = vote_decay_seconds
        self.min_observations = min_observations
        self.min_vote_ratio = min_vote_ratio
        self.confirm_margin = confirm_margin
        self.smoothing_alpha = smoothing_alpha
        self.max_stored_tracks = max_stored_tracks

        self._next_id = 1
        self._active: Dict[int, _TrackState] = {}
        self.all_tracks: Dict[int, _TrackState] = {}

    def _new_state(self, det: RawDetection, frame_idx: int, now_ts: float) -> _TrackState:
        tid = self._next_id
        self._next_id += 1
        state = _TrackState(
            track_id=tid,
            box=(det.x1, det.y1, det.x2, det.y2),
            label=LABEL_UNCERTAIN,
            last_seen_frame=frame_idx,
            last_seen_ts=now_ts,
            min_observations=self.min_observations,
            min_vote_ratio=self.min_vote_ratio,
            confirm_margin=self.confirm_margin,
            vote_window=self.vote_window,
            vote_decay_seconds=self.vote_decay_seconds,
        )
        state.record_observation(
            frame_idx,
            now_ts,
            det.label,
            det.confidence,
            is_confirmed_vote=True,
        )
        return state

    def _expire_tracks(self, frame_idx: int, now_ts: float) -> None:
        stale_ids = []
        for tid, st in self._active.items():
            frame_expired = (frame_idx - st.last_seen_frame) > self.max_age_frames
            time_expired = (
                self.max_age_seconds is not None
                and (now_ts - st.last_seen_ts) > self.max_age_seconds
            )
            if frame_expired or time_expired:
                stale_ids.append(tid)
        for tid in stale_ids:
            del self._active[tid]

        # Bound total memory for long-running live streams
        if len(self.all_tracks) > self.max_stored_tracks:
            excess = len(self.all_tracks) - self.max_stored_tracks
            for old_tid in sorted(self.all_tracks.keys())[:excess]:
                if old_tid not in self._active:
                    del self.all_tracks[old_tid]

    def get_track_streak(self, track_id: Optional[int]) -> int:
        if track_id is None:
            return 0
        st = self._active.get(track_id) or self.all_tracks.get(track_id)
        return st.no_helmet_streak if st is not None else 0

    def update(
        self,
        detections: List[RawDetection],
        frame_idx: int,
        *,
        timestamp: Optional[float] = None,
    ) -> List[RawDetection]:
        now_ts = time.monotonic() if timestamp is None else float(timestamp)
        self._expire_tracks(frame_idx, now_ts)

        # Partition valid person/helmet detections into high vs low confidence (ByteTrack)
        high_indices: List[int] = []
        low_indices: List[int] = []
        for idx, det in enumerate(detections):
            if det.label not in (LABEL_HELMET, LABEL_NO_HELMET, LABEL_UNCERTAIN):
                continue
            if det.confidence >= self.high_conf_threshold:
                high_indices.append(idx)
            elif det.confidence >= self.low_conf_threshold:
                low_indices.append(idx)

        predicted_boxes: Dict[int, Tuple[float, float, float, float]] = {
            tid: st.predict_box(frame_idx - st.last_seen_frame)
            for tid, st in self._active.items()
        }
        all_track_ids = list(self._active.keys())

        # Stage 1: match all active/lost tracks with high-confidence detections
        s1_matches, unmatched_tracks, unmatched_high = _match_boxes_by_iou(
            all_track_ids,
            predicted_boxes,
            high_indices,
            detections,
            self.iou_threshold,
        )

        # Stage 2: recover remaining tracks with low-confidence detections
        s2_matches, still_unmatched_tracks, unmatched_low = _match_boxes_by_iou(
            unmatched_tracks,
            predicted_boxes,
            low_indices,
            detections,
            max(0.20, self.iou_threshold - 0.05),
        )

        # Stage 3: proximity re-association for recently lost tracks over low-FPS streams
        # Prevents track-ID jumps (#7 <-> #6) when a single worker shifts quickly between frames
        # without merging distinct side-by-side workers.
        s3_matches: List[Tuple[int, int]] = []
        if still_unmatched_tracks and unmatched_high:
            prox_pairs: List[Tuple[float, int, int]] = []
            for tid in still_unmatched_tracks:
                st = self._active[tid]
                if (frame_idx - st.last_seen_frame) > 4:
                    continue
                px1, py1, px2, py2 = predicted_boxes[tid]
                pw = max(1.0, px2 - px1)
                ph = max(1.0, py2 - py1)
                pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
                p_area = pw * ph
                max_dist = 0.75 * max(pw, ph)
                for di in unmatched_high:
                    det = detections[di]
                    dw = max(1.0, det.x2 - det.x1)
                    dh = max(1.0, det.y2 - det.y1)
                    dcx, dcy = (det.x1 + det.x2) * 0.5, (det.y1 + det.y2) * 0.5
                    d_area = dw * dh
                    area_ratio = max(p_area / d_area, d_area / p_area)
                    if area_ratio > 2.5:
                        continue
                    dist = float(np.hypot(dcx - pcx, dcy - pcy))
                    iou_val = compute_iou(predicted_boxes[tid], (det.x1, det.y1, det.x2, det.y2))
                    if iou_val >= 0.12 or dist <= max_dist:
                        prox_pairs.append((dist - iou_val * max_dist, tid, di))
            prox_pairs.sort(key=lambda item: item[0])
            used_t: set[int] = set()
            used_d: set[int] = set()
            for _cost, tid, di in prox_pairs:
                if tid in used_t or di in used_d:
                    continue
                used_t.add(tid)
                used_d.add(di)
                s3_matches.append((tid, di))
            still_unmatched_tracks = [tid for tid in still_unmatched_tracks if tid not in used_t]
            unmatched_high = [di for di in unmatched_high if di not in used_d]

        output: List[RawDetection] = []

        def _apply_match(tid: int, det_idx: int, *, is_low_stage: bool) -> None:
            det = detections[det_idx]
            st = self._active[tid]
            frame_gap = max(1, frame_idx - st.last_seen_frame)
            st.update_box((det.x1, det.y1, det.x2, det.y2), frame_gap, self.smoothing_alpha)
            # Only let detections >= uncertain_min_conf cast classification votes
            can_vote = det.confidence >= self.uncertain_min_conf
            obs_lbl = det.label if not is_low_stage or det.confidence >= self.uncertain_min_conf else LABEL_UNCERTAIN
            st.record_observation(
                frame_idx,
                now_ts,
                obs_lbl,
                det.confidence,
                is_confirmed_vote=can_vote,
            )
            bx1, by1, bx2, by2 = st.box
            output.append(
                RawDetection(
                    label=st.label,
                    raw_class=det.raw_class,
                    confidence=det.confidence,
                    x1=bx1,
                    y1=by1,
                    x2=bx2,
                    y2=by2,
                    track_id=tid,
                    raw_label=det.raw_label or det.label,
                    conflict=det.conflict,
                    vote_count=len(st.observations),
                    track_state=st.status,
                )
            )

        for tid, di in s1_matches:
            _apply_match(tid, di, is_low_stage=False)

        for tid, di in s2_matches:
            _apply_match(tid, di, is_low_stage=True)

        for tid, di in s3_matches:
            _apply_match(tid, di, is_low_stage=False)

        # Mark unmatched tracks as lost (keep briefly for occlusion recovery, do not emit stale box)
        for tid in still_unmatched_tracks:
            st = self._active[tid]
            st.status = "lost"
            st.prune_votes(now_ts)

        # Create new tracks for unmatched high-conf detections AND borderline uncertain detections
        # (never spawn brand-new tracks from sub-uncertain noise!)
        new_candidates = unmatched_high + [
            di for di in unmatched_low if detections[di].confidence >= self.uncertain_min_conf
        ]
        for di in new_candidates:
            det = detections[di]
            det_box = (det.x1, det.y1, det.x2, det.y2)
            # Duplicate prevention: do not spawn overlapping tracks on active or just-lost tracks
            if any(
                compute_iou(det_box, st.box) >= (0.50 if st.last_seen_frame == frame_idx else 0.35)
                for st in self._active.values()
                if (frame_idx - st.last_seen_frame) <= 2
            ):
                continue
            state = self._new_state(det, frame_idx, now_ts)
            self._active[state.track_id] = state
            self.all_tracks[state.track_id] = state
            output.append(
                RawDetection(
                    label=state.label,
                    raw_class=det.raw_class,
                    confidence=det.confidence,
                    x1=det.x1,
                    y1=det.y1,
                    x2=det.x2,
                    y2=det.y2,
                    track_id=state.track_id,
                    raw_label=det.raw_label or det.label,
                    conflict=det.conflict,
                    vote_count=len(state.observations),
                    track_state=state.status,
                )
            )

        return output

    def summary_counts(self) -> Tuple[int, int, int, int]:
        """Return (total, helmet, no_helmet, uncertain) across tracked workers."""
        helmet = 0
        no_helmet = 0
        uncertain = 0
        for state in self.all_tracks.values():
            lbl = state.stable_label()
            if lbl == LABEL_NO_HELMET:
                no_helmet += 1
            elif lbl == LABEL_HELMET:
                helmet += 1
            else:
                uncertain += 1
        return helmet + no_helmet + uncertain, helmet, no_helmet, uncertain


class SimpleIoUTracker:
    """Lightweight IoU tracker with safe 3-state sliding-window voting (no tie-to-Helmet bug)."""

    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_age_frames: int = 20,
        *,
        max_age_seconds: Optional[float] = None,
        vote_window: int = 7,
        vote_decay_seconds: float = 5.0,
        min_observations: int = 2,
        min_vote_ratio: float = 0.60,
        confirm_margin: float = 0.15,
        smoothing_alpha: float = 0.70,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self.max_age_seconds = max_age_seconds
        self.vote_window = vote_window
        self.vote_decay_seconds = vote_decay_seconds
        self.min_observations = min_observations
        self.min_vote_ratio = min_vote_ratio
        self.confirm_margin = confirm_margin
        self.smoothing_alpha = smoothing_alpha
        self._next_id = 1
        self._active: Dict[int, _TrackState] = {}
        self.all_tracks: Dict[int, _TrackState] = {}

    def get_track_streak(self, track_id: Optional[int]) -> int:
        if track_id is None:
            return 0
        st = self._active.get(track_id) or self.all_tracks.get(track_id)
        return st.no_helmet_streak if st is not None else 0

    def update(
        self,
        detections: List[RawDetection],
        frame_idx: int,
        *,
        timestamp: Optional[float] = None,
    ) -> List[RawDetection]:
        now_ts = time.monotonic() if timestamp is None else float(timestamp)
        stale_ids = [
            tid
            for tid, st in self._active.items()
            if (frame_idx - st.last_seen_frame) > self.max_age_frames
            or (self.max_age_seconds is not None and (now_ts - st.last_seen_ts) > self.max_age_seconds)
        ]
        for tid in stale_ids:
            del self._active[tid]

        matched_track_ids: set[int] = set()
        output: List[RawDetection] = []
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
                gap = max(1, frame_idx - state.last_seen_frame)
                state.update_box(det_box, gap, self.smoothing_alpha)
                state.record_observation(frame_idx, now_ts, det.label, det.confidence)
                matched_track_ids.add(best_tid)
                bx1, by1, bx2, by2 = state.box
                output.append(
                    RawDetection(
                        label=state.label,
                        raw_class=det.raw_class,
                        confidence=det.confidence,
                        x1=bx1,
                        y1=by1,
                        x2=bx2,
                        y2=by2,
                        track_id=best_tid,
                        raw_label=det.raw_label or det.label,
                        conflict=det.conflict,
                        vote_count=len(state.observations),
                        track_state=state.status,
                    )
                )
            else:
                tid = self._next_id
                self._next_id += 1
                state = _TrackState(
                    track_id=tid,
                    box=det_box,
                    label=LABEL_UNCERTAIN,
                    last_seen_frame=frame_idx,
                    last_seen_ts=now_ts,
                    min_observations=self.min_observations,
                    min_vote_ratio=self.min_vote_ratio,
                    confirm_margin=self.confirm_margin,
                    vote_window=self.vote_window,
                    vote_decay_seconds=self.vote_decay_seconds,
                )
                state.record_observation(frame_idx, now_ts, det.label, det.confidence)
                self._active[tid] = state
                self.all_tracks[tid] = state
                matched_track_ids.add(tid)
                output.append(
                    RawDetection(
                        label=state.label,
                        raw_class=det.raw_class,
                        confidence=det.confidence,
                        x1=det.x1,
                        y1=det.y1,
                        x2=det.x2,
                        y2=det.y2,
                        track_id=tid,
                        raw_label=det.raw_label or det.label,
                        conflict=det.conflict,
                        vote_count=len(state.observations),
                        track_state=state.status,
                    )
                )

        return output

    def summary_counts(self) -> Tuple[int, int, int, int]:
        helmet = 0
        no_helmet = 0
        uncertain = 0
        for state in self.all_tracks.values():
            lbl = state.stable_label()
            if lbl == LABEL_NO_HELMET:
                no_helmet += 1
            elif lbl == LABEL_HELMET:
                helmet += 1
            else:
                uncertain += 1
        return helmet + no_helmet + uncertain, helmet, no_helmet, uncertain


def create_tracker(*, is_live: bool = False, max_age_frames: Optional[int] = None):
    """Factory creating the configured tracker (ByteTrackLite or SimpleIoUTracker)."""
    settings = get_settings()
    age_frames = max_age_frames if max_age_frames is not None else settings.track_max_age_frames
    age_seconds = settings.track_max_age_seconds if is_live else None

    if settings.tracker_type == TRACKER_IOU:
        return SimpleIoUTracker(
            iou_threshold=settings.track_iou_threshold,
            max_age_frames=age_frames,
            max_age_seconds=age_seconds,
            vote_window=settings.track_vote_window,
            vote_decay_seconds=settings.track_vote_decay_seconds,
            min_observations=settings.track_min_observations,
            min_vote_ratio=settings.track_min_vote_ratio,
            confirm_margin=settings.track_confirm_margin,
            smoothing_alpha=settings.track_box_smoothing_alpha,
        )

    return ByteTrackLite(
        iou_threshold=settings.track_iou_threshold,
        high_conf_threshold=settings.track_high_confidence,
        low_conf_threshold=settings.track_low_confidence,
        uncertain_min_conf=settings.uncertain_min_confidence,
        max_age_frames=age_frames,
        max_age_seconds=age_seconds,
        vote_window=settings.track_vote_window,
        vote_decay_seconds=settings.track_vote_decay_seconds,
        min_observations=settings.track_min_observations,
        min_vote_ratio=settings.track_min_vote_ratio,
        confirm_margin=settings.track_confirm_margin,
        smoothing_alpha=settings.track_box_smoothing_alpha,
        max_stored_tracks=settings.track_max_live_tracks if is_live else 5000,
    )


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
    """Thread-safe lazy YOLOv8 / YOLO11 safety helmet detector with hot-reload & 3-state output."""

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
                    "Loaded YOLO helmet model from %s on %s | classes=%s",
                    target_path,
                    self._device,
                    raw_names,
                )
                return True
            except Exception as exc:
                self._model = None
                self._model_mtime = current_mtime
                self._model_path = target_path
                self._load_error = f"Failed to load YOLO model: {exc}"
                logger.exception("Failed to load YOLO weights at %s", target_path)
                return False

    def _ensure_secondary_loaded_locked(self) -> bool:
        """Load optional secondary model (caller MUST hold self._lock)."""
        settings = get_settings()
        if not settings.enable_secondary_ensemble:
            return False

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
            logger.info("Loaded optional secondary helmet model from %s | classes=%s", sec_path, raw_names)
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
        # Run with agnostic_nms=False so overlapping Helmet & No-Helmet proposals can be
        # explicitly inspected for conflict (-> Uncertain) instead of silently suppressed!
        results = model.predict(
            source=prepared_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            agnostic_nms=False,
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
                    raw_label=canonical,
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
        with self._lock:
            configured = self._ensure_loaded()
            sec_ready = self._ensure_secondary_loaded_locked() if configured else False
            device = self._device
            raw_names = dict(self._raw_names)
            mapped_h = list(self._mapped_helmet)
            mapped_nh = list(self._mapped_no_helmet)
            unmapped = list(self._unmapped)
            load_error = self._load_error

        if configured:
            if sec_ready:
                msg = f"YOLO primary + secondary ensemble ready on {device.upper()} ({settings.tracker_type} tracker)."
            else:
                msg = f"YOLO model loaded and ready on {device.upper()} ({settings.tracker_type} tracker)."
            if unmapped:
                msg += f" Ignoring unmapped classes: {', '.join(unmapped)}."
        elif load_error:
            msg = load_error
        else:
            msg = (
                f"Trained YOLO model weights not found at '{settings.display_model_path}'. "
                "Real detection is disabled until best.pt is configured."
            )

        return {
            "model_configured": configured,
            "model_path": settings.display_model_path,
            "secondary_model_configured": sec_ready,
            "secondary_model_path": str(settings.secondary_helmet_model_path),
            "enable_secondary_ensemble": settings.enable_secondary_ensemble,
            "device": device,
            "tracker_type": settings.tracker_type,
            "recommended_live_interval_ms": settings.live_frame_interval_ms,
            "classification_thresholds": {
                "confidence_threshold": settings.confidence_threshold,
                "helmet_min_confidence": settings.helmet_min_confidence,
                "no_helmet_min_confidence": settings.no_helmet_min_confidence,
                "uncertain_min_confidence": settings.uncertain_min_confidence,
                "classification_conflict_margin": settings.classification_conflict_margin,
                "iou_threshold": settings.iou_threshold,
                "track_high_confidence": settings.track_high_confidence,
                "track_low_confidence": settings.track_low_confidence,
                "track_min_observations": settings.track_min_observations,
                "track_vote_window": settings.track_vote_window,
                "track_max_age_seconds": settings.track_max_age_seconds,
                "live_violation_confirm_frames": settings.live_violation_confirm_frames,
            },
            "class_names": {str(k): v for k, v in raw_names.items()},
            "mapped_helmet_classes": mapped_h,
            "mapped_no_helmet_classes": mapped_nh,
            "unmapped_classes": unmapped,
            "load_error": load_error,
            "message": msg,
            "instructions": [] if configured else list(MODEL_SETUP_INSTRUCTIONS),
        }

    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        imgsz: Optional[int] = None,
        for_tracking: bool = False,
    ) -> List[RawDetection]:
        """Run YOLO inference with conflict detection & honest 3-state classification."""
        settings = get_settings()
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        prepared = (
            enhance_low_light_frame(
                frame_bgr,
                mean_threshold=settings.low_light_mean_threshold,
                std_threshold=settings.low_light_std_threshold,
            )
            if settings.enable_low_light_enhancement
            else frame_bgr
        )
        target_imgsz = int(imgsz or settings.helmet_imgsz_live)
        raw_conf = (
            min(settings.confidence_threshold, settings.track_low_confidence)
            if for_tracking
            else min(settings.confidence_threshold, settings.uncertain_min_confidence)
        )

        with self._lock:
            if not self._ensure_loaded() or self._model is None:
                reason = (
                    self._load_error
                    or f"YOLO model weights not found at '{settings.display_model_path}'. "
                    "Please place your trained best.pt file there before running detection."
                )
                raise ModelNotConfiguredError(reason, settings.display_model_path)

            has_secondary = self._ensure_secondary_loaded_locked()
            primary_dets = self._run_model(
                self._model,
                self._class_map,
                self._raw_names,
                prepared,
                conf=raw_conf,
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
                    conf=raw_conf,
                    iou=settings.iou_threshold,
                    imgsz=target_imgsz,
                )

        return fuse_ensemble_detections(
            primary_dets,
            secondary_dets,
            iou_threshold=0.40,
            helmet_min_conf=settings.helmet_min_confidence,
            no_helmet_min_conf=settings.no_helmet_min_confidence,
            uncertain_min_conf=settings.uncertain_min_confidence,
            conflict_margin=settings.classification_conflict_margin,
            keep_low_conf_for_tracking=for_tracking,
        )


class VehicleDetector:
    """Optional silent motorcycle-only locator (COCO class 3). Never draws vehicle boxes."""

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
        if not settings.enable_plate_features:
            return False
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
                logger.warning("Optional motorcycle model unavailable (%s): %s", target_path, exc)
                return False

    def get_status(self) -> Dict[str, object]:
        settings = get_settings()
        configured = self._ensure_loaded()
        return {
            "vehicle_model_configured": configured,
            "vehicle_model_path": settings.display_vehicle_model_path,
            "vehicle_classes": ["Motorcycle"] if configured else [],
            "vehicle_load_error": self._load_error,
        }

    def predict_frame(self, frame_bgr: np.ndarray) -> List[RawDetection]:
        settings = get_settings()
        if not settings.enable_plate_features:
            return []
        if not self._ensure_loaded() or self._model is None:
            return []

        try:
            with self._lock:
                results = self._model.predict(
                    source=frame_bgr,
                    conf=settings.vehicle_confidence_threshold,
                    iou=settings.iou_threshold,
                    classes=[3],
                    device=self._device,
                    verbose=False,
                )
        except Exception as exc:
            logger.warning("Optional motorcycle prediction failed: %s", exc)
            return []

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
    """Optional dedicated YOLOv8 bike license plate detector (backend/models/plate_detector.pt)."""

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
        if not settings.enable_plate_features:
            return False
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
                logger.info("Loaded optional license plate detector from %s on %s", target_path, self._device)
                return True
            except Exception as exc:
                self._model = None
                self._model_mtime = current_mtime
                self._model_path = target_path
                self._load_error = str(exc)
                logger.warning("Optional license plate model unavailable (%s): %s", target_path, exc)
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
        settings = get_settings()
        if not settings.enable_plate_features:
            return []
        if not self._ensure_loaded() or self._model is None or region_bgr is None or region_bgr.size == 0:
            return []

        try:
            with self._lock:
                results = self._model.predict(
                    source=region_bgr,
                    conf=settings.plate_confidence_threshold,
                    iou=0.45,
                    device=self._device,
                    verbose=False,
                )
        except Exception as exc:
            logger.warning("Optional license plate prediction failed: %s", exc)
            return []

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
    """Locate bike license plates cleanly, enhance for sharpness, and read text when OCR is available.

    Never fabricates plate numbers when OCR or optional models are unavailable.
    """
    settings = get_settings()
    if not settings.enable_plate_features:
        return []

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
