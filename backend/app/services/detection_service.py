"""Orchestration for image, video, and live camera detection plus history CRUD."""

from datetime import datetime, timedelta
import logging
import math
from pathlib import Path
import time
from typing import List, Optional

import cv2
from fastapi import HTTPException, UploadFile, status
import numpy as np
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, joinedload

from app.core.config import get_settings
from app.core.constants import (
    ALERT_MESSAGE,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    DetectionType,
    LABEL_HELMET,
    LABEL_NO_HELMET,
    ViolationStatus,
)
from app.models.alert import SafetyAlert
from app.models.detection import DetectionRecord
from app.schemas.detection import (
    AlertSummary,
    BoundingBoxDetection,
    DetectionHistoryDetailResponse,
    DetectionRecordItem,
    ImageDetectionResponse,
    LiveDetectionResponse,
    PaginatedHistoryResponse,
    VideoDetectionResponse,
)
from app.services.alert_service import create_safety_alert, live_cooldown_tracker
from app.services.detector import (
    ExtractedPlateEvidence,
    ModelNotConfiguredError,
    RawDetection,
    SimpleIoUTracker,
    calculate_compliance,
    draw_detections,
    extract_bike_plate_evidence,
    helmet_detector,
    transcode_to_h264,
    vehicle_detector,
)
from app.services.vehicle_service import (
    save_plate_evidence,
    serialize_vehicle,
    vehicle_cooldown_tracker,
)
import threading


class _LiveViolationConfirmer:
    """Requires consecutive No-Helmet frames before raising a live alert (reduces flicker)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._streaks: dict[str, int] = {}

    def update(self, session_key: str, has_violation: bool, required_frames: int) -> bool:
        with self._lock:
            if not has_violation:
                self._streaks[session_key] = 0
                return False
            streak = self._streaks.get(session_key, 0) + 1
            self._streaks[session_key] = streak
            return streak >= max(1, required_frames)

    def clear(self) -> None:
        with self._lock:
            self._streaks.clear()


live_violation_confirmer = _LiveViolationConfirmer()
from app.services.storage import (
    db_path_to_api_url,
    new_processed_path,
    read_upload_bytes_limited,
    safe_delete_db_file,
    save_upload_file,
)

logger = logging.getLogger(__name__)


def _violation_status_for(total_workers: int, no_helmet_count: int) -> str:
    if no_helmet_count > 0:
        return ViolationStatus.VIOLATION.value
    if total_workers > 0:
        return ViolationStatus.COMPLIANT.value
    return ViolationStatus.NO_WORKERS.value


def _to_bbox_schemas(
    detections: List[RawDetection],
    width: int,
    height: int,
) -> List[BoundingBoxDetection]:
    w = max(1, width)
    h = max(1, height)
    return [
        BoundingBoxDetection(
            label=d.label,
            raw_class=d.raw_class,
            confidence=d.confidence,
            x1=round(d.x1, 1),
            y1=round(d.y1, 1),
            x2=round(d.x2, 1),
            y2=round(d.y2, 1),
            nx1=round(max(0.0, min(1.0, d.x1 / w)), 4),
            ny1=round(max(0.0, min(1.0, d.y1 / h)), 4),
            nx2=round(max(0.0, min(1.0, d.x2 / w)), 4),
            ny2=round(max(0.0, min(1.0, d.y2 / h)), 4),
            track_id=d.track_id,
        )
        for d in detections
    ]


def _serialize_alert_summary(alert: SafetyAlert) -> AlertSummary:
    return AlertSummary(
        id=alert.id,
        detection_id=alert.detection_id,
        alert_message=alert.alert_message,
        alert_status=alert.alert_status,
        captured_image_url=db_path_to_api_url(alert.captured_image_path),
        created_at=alert.created_at,
    )


def _serialize_record(record: DetectionRecord) -> DetectionRecordItem:
    return DetectionRecordItem(
        id=record.id,
        detection_type=record.detection_type,
        total_workers=record.total_workers,
        helmet_count=record.helmet_count,
        no_helmet_count=record.no_helmet_count,
        compliance_percentage=float(record.compliance_percentage),
        violation_status=record.violation_status,
        original_file_path=record.original_file_path,
        processed_file_path=record.processed_file_path,
        original_file_url=db_path_to_api_url(record.original_file_path),
        processed_file_url=db_path_to_api_url(record.processed_file_path),
        created_at=record.created_at,
    )


def _ensure_model_ready() -> None:
    """Fail fast with HTTP 503 before persisting uploads if best.pt is missing or invalid."""
    status_info = helmet_detector.get_status()
    if not status_info["model_configured"]:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "MODEL_NOT_CONFIGURED",
                "message": status_info["message"],
                "model_path": status_info["model_path"],
                "instructions": status_info["instructions"],
            },
        )


def _decode_image_from_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG image.",
        )
    return image


def _resize_if_needed(frame: np.ndarray, max_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if max_width > 0 and width > max_width:
        scale = max_width / float(width)
        new_h = max(2, int(round(height * scale)))
        # Ensure even dimensions for H.264 yuv420p encoding
        new_w = max_width - (max_width % 2)
        new_h = new_h - (new_h % 2)
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    # Ensure even dimensions for H.264 compatibility
    even_w = width - (width % 2)
    even_h = height - (height % 2)
    if even_w != width or even_h != height:
        return frame[:even_h, :even_w]
    return frame


async def process_image_detection(upload: UploadFile, db: Session) -> ImageDetectionResponse:
    """Validate, detect helmets via YOLOv8, annotate, persist DB record & alert."""
    _ensure_model_ready()
    settings = get_settings()

    orig_abs, orig_rel = await save_upload_file(
        upload,
        allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
        max_size_bytes=settings.max_image_size_bytes,
        kind="image",
        prefix="img_orig",
    )

    frame = cv2.imread(str(orig_abs), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        safe_delete_db_file(orig_rel)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode uploaded image. Please upload a valid JPG, JPEG, or PNG file.",
        )

    try:
        raw_detections = helmet_detector.predict_frame(frame, imgsz=settings.helmet_imgsz_image)
        bike_dets = vehicle_detector.predict_frame(frame)
    except ModelNotConfiguredError as exc:
        safe_delete_db_file(orig_rel)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "MODEL_NOT_CONFIGURED", "message": exc.message, "model_path": exc.model_path},
        ) from exc

    height, width = frame.shape[:2]
    helmet_count = sum(1 for d in raw_detections if d.label == LABEL_HELMET)
    no_helmet_count = sum(1 for d in raw_detections if d.label == LABEL_NO_HELMET)
    total_workers = helmet_count + no_helmet_count
    avg_conf = (
        round(sum(d.confidence for d in raw_detections) / len(raw_detections), 4)
        if raw_detections
        else 0.0
    )
    compliance = calculate_compliance(helmet_count, total_workers)
    violation_status = _violation_status_for(total_workers, no_helmet_count)

    # Clean evidence image: ONLY Helmet (Green) and No Helmet (Red) boxes — no vehicle boxes!
    annotated = draw_detections(frame, raw_detections)
    proc_abs, proc_rel = new_processed_path("img_det", ".jpg")
    saved_ok = cv2.imwrite(str(proc_abs), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not saved_ok:
        safe_delete_db_file(orig_rel)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save processed detection image.",
        )

    record = DetectionRecord(
        detection_type=DetectionType.IMAGE.value,
        total_workers=total_workers,
        helmet_count=helmet_count,
        no_helmet_count=no_helmet_count,
        compliance_percentage=compliance,
        violation_status=violation_status,
        original_file_path=orig_rel,
        processed_file_path=proc_rel,
    )
    db.add(record)
    db.flush()

    created_alert: Optional[SafetyAlert] = None
    if no_helmet_count > 0:
        created_alert = create_safety_alert(
            db,
            detection_id=record.id,
            captured_image_path=proc_rel,
            alert_message=ALERT_MESSAGE,
        )

    plate_evidences = extract_bike_plate_evidence(
        frame,
        bike_dets,
        has_violation=(no_helmet_count > 0),
    )
    saved_plates = [
        save_plate_evidence(
            db,
            evidence=ev,
            source_type=DetectionType.IMAGE.value,
            full_frame_rel_path=proc_rel,
            detection_id=record.id,
            alert_id=created_alert.id if created_alert else None,
        )
        for ev in plate_evidences
    ]

    db.commit()
    db.refresh(record)
    if created_alert is not None:
        db.refresh(created_alert)
    for vc in saved_plates:
        db.refresh(vc)

    proc_url = db_path_to_api_url(proc_rel) or ""
    return ImageDetectionResponse(
        id=record.id,
        detection_type=record.detection_type,
        total_workers=total_workers,
        helmet_count=helmet_count,
        no_helmet_count=no_helmet_count,
        average_confidence=round(avg_conf * 100, 2),
        compliance_percentage=compliance,
        violation_status=violation_status,
        original_image_url=db_path_to_api_url(orig_rel),
        processed_image_url=proc_url,
        processed_filename=proc_abs.name,
        detections=_to_bbox_schemas(raw_detections, width, height),
        vehicle_count=len(saved_plates),
        vehicle_detections=[],  # Vehicles are intentionally NOT indicated with boxes
        captured_vehicles=[serialize_vehicle(vc) for vc in saved_plates],
        alert=_serialize_alert_summary(created_alert) if created_alert else None,
        created_at=record.created_at,
    )


async def process_video_detection(
    upload: UploadFile,
    db: Session,
    *,
    frame_skip: Optional[int] = None,
) -> VideoDetectionResponse:
    """Stream-process an uploaded video frame-by-frame with IoU tracking & alert cooldown."""
    _ensure_model_ready()
    settings = get_settings()

    orig_abs, orig_rel = await save_upload_file(
        upload,
        allowed_extensions=ALLOWED_VIDEO_EXTENSIONS,
        max_size_bytes=settings.max_video_size_bytes,
        kind="video",
        prefix="vid_orig",
    )

    cap = cv2.VideoCapture(str(orig_abs))
    if not cap.isOpened():
        cap.release()
        safe_delete_db_file(orig_rel)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not open uploaded video. Ensure it is a valid MP4, AVI, or MOV file.",
        )

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if 1.0 <= raw_fps <= 120.0 else 25.0
    reported_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, min(10, int(frame_skip if frame_skip is not None else settings.video_default_frame_skip)))

    raw_tmp_abs, _raw_tmp_rel = new_processed_path("vid_raw", ".mp4")
    proc_abs, proc_rel = new_processed_path("vid_det", ".mp4")
    writer: Optional[cv2.VideoWriter] = None

    tracker = SimpleIoUTracker(iou_threshold=0.30, max_age_frames=max(15, int(fps * 1.2)))
    alert_snapshot_paths: List[str] = []
    last_alert_time_sec = -1e9
    alert_cooldown_sec = settings.video_alert_cooldown_seconds
    max_alerts = settings.video_max_alerts

    last_vehicle_dets: List[RawDetection] = []
    pending_plate_captures: List[tuple[ExtractedPlateEvidence, str]] = []
    vehicle_frame_dets = 0
    last_vehicle_cap_sec = -1e9
    veh_cooldown_sec = settings.video_vehicle_cooldown_seconds
    max_veh_caps = settings.video_max_vehicle_captures

    frame_idx = 0
    frames_processed = 0
    last_detections: List[RawDetection] = []
    helmet_frame_dets = 0
    no_helmet_frame_dets = 0
    peak_workers = 0
    peak_no_helmet = 0
    confidence_sum = 0.0
    confidence_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame = _resize_if_needed(frame, settings.video_max_width)
            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(raw_tmp_abs), fourcc, fps, (w, h))
                if not writer.isOpened():
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="Failed to initialize video writer for processed output.",
                    )

            run_inference = (frame_idx % stride == 0)
            if run_inference:
                try:
                    raw_dets = helmet_detector.predict_frame(frame, imgsz=settings.helmet_imgsz_video)
                    last_vehicle_dets = vehicle_detector.predict_frame(frame)
                except ModelNotConfiguredError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail={"code": "MODEL_NOT_CONFIGURED", "message": exc.message, "model_path": exc.model_path},
                    ) from exc

                last_detections = tracker.update(raw_dets, frame_idx)
                frames_processed += 1

                frame_h = sum(1 for d in last_detections if d.label == LABEL_HELMET)
                frame_nh = sum(1 for d in last_detections if d.label == LABEL_NO_HELMET)
                helmet_frame_dets += frame_h
                no_helmet_frame_dets += frame_nh
                vehicle_frame_dets += len(last_vehicle_dets)
                peak_workers = max(peak_workers, frame_h + frame_nh)
                peak_no_helmet = max(peak_no_helmet, frame_nh)
                for det in last_detections:
                    confidence_sum += det.confidence
                    confidence_count += 1

                # Only draw Helmet / No Helmet boxes — never indicate vehicles on video!
                annotated = draw_detections(frame, last_detections)
                video_time_sec = frame_idx / fps
                current_alert_snap: Optional[str] = None
                if (
                    frame_nh > 0
                    and len(alert_snapshot_paths) < max_alerts
                    and (video_time_sec - last_alert_time_sec) >= alert_cooldown_sec
                ):
                    snap_abs, snap_rel = new_processed_path("vid_alert", ".jpg")
                    if cv2.imwrite(str(snap_abs), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                        alert_snapshot_paths.append(snap_rel)
                        current_alert_snap = snap_rel
                        last_alert_time_sec = video_time_sec

                if (
                    (last_vehicle_dets or frame_nh > 0)
                    and len(pending_plate_captures) < max_veh_caps
                    and (video_time_sec - last_vehicle_cap_sec) >= veh_cooldown_sec
                ):
                    plate_hits = extract_bike_plate_evidence(
                        frame,
                        last_vehicle_dets,
                        has_violation=(frame_nh > 0),
                    )
                    if plate_hits:
                        veh_full_rel = current_alert_snap
                        if veh_full_rel is None:
                            v_abs, v_rel = new_processed_path("vid_ev", ".jpg")
                            if cv2.imwrite(str(v_abs), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                                veh_full_rel = v_rel
                        if veh_full_rel is not None:
                            for ev in plate_hits:
                                if len(pending_plate_captures) >= max_veh_caps:
                                    break
                                pending_plate_captures.append((ev, veh_full_rel))
                            last_vehicle_cap_sec = video_time_sec
            else:
                annotated = draw_detections(frame, last_detections)

            writer.write(annotated)
            frame_idx += 1
    except Exception:
        if writer is not None:
            writer.release()
        cap.release()
        raw_tmp_abs.unlink(missing_ok=True)
        proc_abs.unlink(missing_ok=True)
        for snap in alert_snapshot_paths:
            safe_delete_db_file(snap)
        for _ev, v_rel in pending_plate_captures:
            safe_delete_db_file(v_rel)
        safe_delete_db_file(orig_rel)
        raise
    finally:
        if writer is not None:
            writer.release()
        cap.release()

    if frame_idx == 0:
        raw_tmp_abs.unlink(missing_ok=True)
        for snap in alert_snapshot_paths:
            safe_delete_db_file(snap)
        for _ev, v_rel in pending_plate_captures:
            safe_delete_db_file(v_rel)
        safe_delete_db_file(orig_rel)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded video contains no readable frames.",
        )

    codec = transcode_to_h264(raw_tmp_abs, proc_abs)

    total_workers, helmet_count, no_helmet_count = tracker.summary_counts()
    compliance = calculate_compliance(helmet_count, total_workers)
    violation_status = _violation_status_for(total_workers, no_helmet_count)
    avg_conf = (confidence_sum / confidence_count) if confidence_count > 0 else 0.0
    duration_seconds = round(frame_idx / fps, 2)

    record = DetectionRecord(
        detection_type=DetectionType.VIDEO.value,
        total_workers=total_workers,
        helmet_count=helmet_count,
        no_helmet_count=no_helmet_count,
        compliance_percentage=compliance,
        violation_status=violation_status,
        original_file_path=orig_rel,
        processed_file_path=proc_rel,
    )
    db.add(record)
    db.flush()

    created_alerts: List[SafetyAlert] = []
    if no_helmet_count > 0:
        if alert_snapshot_paths:
            for snap_rel in alert_snapshot_paths:
                created_alerts.append(
                    create_safety_alert(
                        db,
                        detection_id=record.id,
                        captured_image_path=snap_rel,
                        alert_message=ALERT_MESSAGE,
                    )
                )
        else:
            created_alerts.append(
                create_safety_alert(
                    db,
                    detection_id=record.id,
                    captured_image_path=None,
                    alert_message=ALERT_MESSAGE,
                )
            )

    saved_video_vehicles = []
    first_alert_id = created_alerts[0].id if created_alerts else None
    for ev, v_full_rel in pending_plate_captures:
        saved_video_vehicles.append(
            save_plate_evidence(
                db,
                evidence=ev,
                source_type=DetectionType.VIDEO.value,
                full_frame_rel_path=v_full_rel,
                detection_id=record.id,
                alert_id=first_alert_id,
            )
        )

    db.commit()
    db.refresh(record)
    for alert in created_alerts:
        db.refresh(alert)
    for vc in saved_video_vehicles:
        db.refresh(vc)

    return VideoDetectionResponse(
        id=record.id,
        detection_type=record.detection_type,
        total_workers=total_workers,
        helmet_count=helmet_count,
        no_helmet_count=no_helmet_count,
        frame_detections_total=helmet_frame_dets + no_helmet_frame_dets,
        helmet_frame_detections=helmet_frame_dets,
        no_helmet_frame_detections=no_helmet_frame_dets,
        peak_workers_in_frame=peak_workers,
        peak_no_helmet_in_frame=peak_no_helmet,
        average_confidence=round(avg_conf * 100, 2),
        compliance_percentage=compliance,
        violation_status=violation_status,
        total_frames=max(frame_idx, reported_total_frames),
        frames_processed=frames_processed,
        frame_skip=stride,
        fps=round(fps, 2),
        duration_seconds=duration_seconds,
        codec=codec,
        original_video_url=db_path_to_api_url(orig_rel),
        processed_video_url=db_path_to_api_url(proc_rel) or "",
        processed_filename=proc_abs.name,
        alerts_created=len(created_alerts),
        alerts=[_serialize_alert_summary(a) for a in created_alerts],
        vehicles_captured=len(saved_video_vehicles),
        vehicle_frame_detections=vehicle_frame_dets,
        captured_vehicles=[serialize_vehicle(vc) for vc in saved_video_vehicles],
        created_at=record.created_at,
    )


async def process_live_frame(
    upload: UploadFile,
    db: Session,
    *,
    admin_id: int,
    session_id: str,
) -> LiveDetectionResponse:
    """Process one live webcam frame with cooldown-gated DB persistence & alerts."""
    _ensure_model_ready()
    settings = get_settings()

    started = time.perf_counter()
    raw_bytes = await read_upload_bytes_limited(upload, settings.max_live_frame_size_bytes, "live frame")
    frame = _decode_image_from_bytes(raw_bytes)
    height, width = frame.shape[:2]

    try:
        raw_detections = helmet_detector.predict_frame(frame, imgsz=settings.helmet_imgsz_live)
    except ModelNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "MODEL_NOT_CONFIGURED", "message": exc.message, "model_path": exc.model_path},
        ) from exc

    helmet_count = sum(1 for d in raw_detections if d.label == LABEL_HELMET)
    no_helmet_count = sum(1 for d in raw_detections if d.label == LABEL_NO_HELMET)
    total_workers = helmet_count + no_helmet_count
    avg_conf = (
        round(sum(d.confidence for d in raw_detections) / len(raw_detections), 4)
        if raw_detections
        else 0.0
    )
    compliance = calculate_compliance(helmet_count, total_workers)
    violation_status = _violation_status_for(total_workers, no_helmet_count)

    clean_session = (session_id or "default")[:64]
    session_key = f"{admin_id}:{clean_session}"

    # Temporal confirmation suppresses 1-frame false-positive flicker alerts
    confirmed_violation = live_violation_confirmer.update(
        session_key,
        has_violation=(no_helmet_count > 0),
        required_frames=settings.live_violation_confirm_frames,
    )

    should_save_record, should_create_alert, cooldown_active, cooldown_remaining = (
        live_cooldown_tracker.evaluate(
            session_key,
            has_violation=confirmed_violation,
            has_detections=total_workers > 0,
            alert_cooldown_seconds=settings.live_alert_cooldown_seconds,
            record_interval_seconds=settings.live_record_interval_seconds,
        )
    )

    saved_record_id: Optional[int] = None
    created_alert: Optional[SafetyAlert] = None
    saved_proc_url: Optional[str] = None
    saved_proc_rel: Optional[str] = None
    saved_plates = []

    if should_save_record:
        # Clean evidence frame: ONLY Helmet (Green) and No Helmet (Red) boxes!
        annotated = draw_detections(frame, raw_detections)
        snap_abs, snap_rel = new_processed_path("live_det", ".jpg")
        saved_ok = cv2.imwrite(str(snap_abs), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        saved_proc_rel = snap_rel if saved_ok else None

        record = DetectionRecord(
            detection_type=DetectionType.LIVE_CAMERA.value,
            total_workers=total_workers,
            helmet_count=helmet_count,
            no_helmet_count=no_helmet_count,
            compliance_percentage=compliance,
            violation_status=violation_status,
            original_file_path=None,
            processed_file_path=saved_proc_rel,
        )
        db.add(record)
        db.flush()
        saved_record_id = record.id
        saved_proc_url = db_path_to_api_url(saved_proc_rel)

        if should_create_alert:
            created_alert = create_safety_alert(
                db,
                detection_id=record.id,
                captured_image_path=saved_proc_rel,
                alert_message=ALERT_MESSAGE,
            )

    # Fast path: only run heavy bike locator + plate OCR when violation triggers
    # or when plate scan cooldown allows (keeps live helmet tracking ~80-120ms on CPU!)
    should_scan_plates = should_create_alert or (
        confirmed_violation
        and vehicle_cooldown_tracker.should_capture(
            session_key,
            cooldown_seconds=settings.vehicle_capture_cooldown_seconds,
            force=False,
        )
    )
    if should_scan_plates:
        if should_create_alert:
            vehicle_cooldown_tracker.should_capture(
                session_key,
                cooldown_seconds=settings.vehicle_capture_cooldown_seconds,
                force=True,
            )
        bike_dets = vehicle_detector.predict_frame(frame)
        plate_evidences = extract_bike_plate_evidence(
            frame,
            bike_dets,
            has_violation=confirmed_violation,
        )
        if plate_evidences:
            veh_full_rel = saved_proc_rel
            if veh_full_rel is None:
                annotated = draw_detections(frame, raw_detections)
                v_abs, v_rel = new_processed_path("live_ev", ".jpg")
                if cv2.imwrite(str(v_abs), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                    veh_full_rel = v_rel
            for ev in plate_evidences:
                saved_plates.append(
                    save_plate_evidence(
                        db,
                        evidence=ev,
                        source_type=DetectionType.LIVE_CAMERA.value,
                        full_frame_rel_path=veh_full_rel,
                        detection_id=saved_record_id,
                        alert_id=created_alert.id if created_alert else None,
                    )
                )

    if should_save_record or saved_plates:
        db.commit()
        if created_alert is not None:
            db.refresh(created_alert)
        for vc in saved_plates:
            db.refresh(vc)

    processing_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return LiveDetectionResponse(
        session_id=clean_session,
        total_workers=total_workers,
        helmet_count=helmet_count,
        no_helmet_count=no_helmet_count,
        average_confidence=round(avg_conf * 100, 2),
        compliance_percentage=compliance,
        violation_status=violation_status,
        detections=_to_bbox_schemas(raw_detections, width, height),
        vehicle_count=len(saved_plates),
        vehicle_detections=[],  # Vehicles are intentionally NOT indicated with boxes
        vehicle_captured=bool(saved_plates),
        captured_vehicles=[serialize_vehicle(vc) for vc in saved_plates],
        warning_active=no_helmet_count > 0,
        warning_message=ALERT_MESSAGE if no_helmet_count > 0 else None,
        record_saved=saved_record_id is not None,
        record_id=saved_record_id,
        alert_created=created_alert is not None,
        cooldown_active=cooldown_active,
        cooldown_remaining_seconds=cooldown_remaining,
        alert=_serialize_alert_summary(created_alert) if created_alert else None,
        processed_image_url=saved_proc_url,
        frame_width=width,
        frame_height=height,
        processing_ms=processing_ms,
    )


def list_detection_history(
    db: Session,
    *,
    search: Optional[str] = None,
    detection_type: Optional[str] = None,
    violation_status: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    page: int = 1,
    page_size: int = 15,
) -> PaginatedHistoryResponse:
    query = select(DetectionRecord)
    count_query = select(func.count(DetectionRecord.id))

    filters = []
    if detection_type and detection_type != "All":
        filters.append(DetectionRecord.detection_type == detection_type)
    if violation_status and violation_status != "All":
        filters.append(DetectionRecord.violation_status == violation_status)
    if start_date:
        filters.append(DetectionRecord.created_at >= datetime.fromisoformat(start_date))
    if end_date:
        filters.append(DetectionRecord.created_at < datetime.fromisoformat(end_date) + timedelta(days=1))
    if search:
        term = search.strip()
        if term:
            like = f"%{term}%"
            conds = [
                DetectionRecord.detection_type.ilike(like),
                DetectionRecord.violation_status.ilike(like),
            ]
            if term.isdigit():
                conds.append(DetectionRecord.id == int(term))
            filters.append(or_(*conds))

    for cond in filters:
        query = query.where(cond)
        count_query = count_query.where(cond)

    total = int(db.execute(count_query).scalar() or 0)
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    offset = (page - 1) * page_size

    rows = db.execute(
        query.order_by(DetectionRecord.created_at.desc(), DetectionRecord.id.desc())
        .offset(offset)
        .limit(page_size)
    ).scalars().all()

    return PaginatedHistoryResponse(
        items=[_serialize_record(row) for row in rows],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


def get_detection_detail(db: Session, detection_id: int) -> DetectionHistoryDetailResponse:
    record = db.execute(
        select(DetectionRecord)
        .options(joinedload(DetectionRecord.alerts))
        .where(DetectionRecord.id == detection_id)
    ).unique().scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection record not found.")

    base = _serialize_record(record)
    return DetectionHistoryDetailResponse(
        **base.model_dump(),
        alerts=[
            _serialize_alert_summary(a)
            for a in sorted(record.alerts, key=lambda x: x.created_at, reverse=True)
        ],
    )


def delete_detection_record(db: Session, detection_id: int) -> None:
    record = db.execute(
        select(DetectionRecord)
        .options(joinedload(DetectionRecord.alerts))
        .where(DetectionRecord.id == detection_id)
    ).unique().scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection record not found.")

    files_to_remove = [record.original_file_path, record.processed_file_path]
    for alert in record.alerts:
        files_to_remove.append(alert.captured_image_path)

    db.delete(record)
    db.commit()

    for db_path in set(filter(None, files_to_remove)):
        safe_delete_db_file(db_path)


def _delete_records_and_files(db: Session, records: List[DetectionRecord]) -> int:
    if not records:
        return 0
    files_to_remove: set[str] = set()
    for record in records:
        if record.original_file_path:
            files_to_remove.add(record.original_file_path)
        if record.processed_file_path:
            files_to_remove.add(record.processed_file_path)
        for alert in record.alerts:
            if alert.captured_image_path:
                files_to_remove.add(alert.captured_image_path)
        db.delete(record)

    count = len(records)
    db.commit()
    for db_path in files_to_remove:
        safe_delete_db_file(db_path)
    return count


def bulk_delete_detection_records(db: Session, ids: List[int]) -> int:
    unique_ids = list({int(i) for i in ids if int(i) > 0})
    if not unique_ids:
        return 0
    records = db.execute(
        select(DetectionRecord)
        .options(joinedload(DetectionRecord.alerts))
        .where(DetectionRecord.id.in_(unique_ids))
    ).unique().scalars().all()
    return _delete_records_and_files(db, records)


def delete_filtered_detection_records(
    db: Session,
    *,
    detection_type: Optional[str] = None,
    violation_status: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> int:
    query = select(DetectionRecord).options(joinedload(DetectionRecord.alerts))
    if detection_type and detection_type != "All":
        query = query.where(DetectionRecord.detection_type == detection_type)
    if violation_status and violation_status != "All":
        query = query.where(DetectionRecord.violation_status == violation_status)
    if start_date:
        query = query.where(DetectionRecord.created_at >= datetime.fromisoformat(start_date))
    if end_date:
        query = query.where(DetectionRecord.created_at < datetime.fromisoformat(end_date) + timedelta(days=1))

    records = db.execute(query).unique().scalars().all()
    return _delete_records_and_files(db, records)
