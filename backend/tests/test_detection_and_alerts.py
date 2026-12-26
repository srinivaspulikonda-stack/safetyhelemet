"""Image, video, live camera detection, missing-model honesty, and alert management tests."""

import io
from pathlib import Path

import cv2
import numpy as np

from app.core.constants import ALERT_MESSAGE, LABEL_HELMET, LABEL_NO_HELMET
from app.services.detector import (
    RawDetection,
    helmet_detector,
    plate_detector,
    plate_ocr,
    suppress_overlapping_detections,
    vehicle_detector,
)


def _make_jpeg_bytes(width: int = 320, height: int = 240) -> bytes:
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_mp4_bytes(tmp_path: Path, frames: int = 12, width: int = 320, height: int = 240) -> bytes:
    vid_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((height, width, 3), (i * 15) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return vid_path.read_bytes()


def _mock_ready_model(monkeypatch, predictor):
    monkeypatch.setattr(
        helmet_detector,
        "get_status",
        lambda: {
            "model_configured": True,
            "model_path": "backend/models/best.pt",
            "device": "cpu",
            "class_names": {"0": "With Helmet", "1": "Without Helmet"},
            "mapped_helmet_classes": ["With Helmet"],
            "mapped_no_helmet_classes": ["Without Helmet"],
            "unmapped_classes": [],
            "load_error": None,
            "message": "YOLOv8 model loaded and ready on CPU.",
            "instructions": [],
        },
    )
    monkeypatch.setattr(
        helmet_detector,
        "predict_frame",
        lambda frame, imgsz=None, for_tracking=False: predictor(frame),
    )


def test_missing_model_returns_503_and_creates_no_fake_records(test_env, auth_headers):
    client = test_env["client"]

    status_resp = client.get("/api/detection/model-status", headers=auth_headers)
    assert status_resp.status_code == 200
    assert status_resp.json()["model_configured"] is False
    assert status_resp.json()["instructions"]

    img_bytes = _make_jpeg_bytes()
    det_resp = client.post(
        "/api/detection/image",
        headers=auth_headers,
        files={"file": ("worker.jpg", io.BytesIO(img_bytes), "image/jpeg")},
    )
    assert det_resp.status_code == 503
    assert det_resp.json()["detail"]["code"] == "MODEL_NOT_CONFIGURED"

    stats = client.get("/api/dashboard/statistics", headers=auth_headers).json()
    assert stats["total_detections"] == 0
    assert stats["safety_compliance_percentage"] == 0.0


def test_image_detection_compliant_and_violation_and_multiple_workers(test_env, auth_headers, monkeypatch):
    client = test_env["client"]
    img_bytes = _make_jpeg_bytes()

    # 1. All compliant workers
    _mock_ready_model(
        monkeypatch,
        lambda _frame: [
            RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.95, x1=20, y1=20, x2=120, y2=140),
        ],
    )
    r1 = client.post(
        "/api/detection/image",
        headers=auth_headers,
        files={"file": ("safe.jpg", io.BytesIO(img_bytes), "image/jpeg")},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["total_workers"] == 1
    assert d1["helmet_count"] == 1
    assert d1["no_helmet_count"] == 0
    assert d1["compliance_percentage"] == 100.0
    assert d1["violation_status"] == "Compliant"
    assert d1["alert"] is None

    # Protected media download works with JWT (and rejects anonymous when auth_required=True)
    from app.core.config import get_settings
    monkeypatch.setattr(get_settings(), "auth_required", True)
    assert client.get(d1["processed_image_url"]).status_code == 401
    dl = client.get(d1["processed_image_url"], headers=auth_headers)
    monkeypatch.setattr(get_settings(), "auth_required", False)
    assert dl.status_code == 200
    assert dl.headers["content-type"].startswith("image/")

    # 2. Multiple workers (2 helmet + 1 no helmet)
    _mock_ready_model(
        monkeypatch,
        lambda _frame: [
            RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.92, x1=10, y1=10, x2=80, y2=100),
            RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.89, x1=100, y1=10, x2=170, y2=100),
            RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.91, x1=200, y1=15, x2=290, y2=120),
        ],
    )
    r2 = client.post(
        "/api/detection/image",
        headers=auth_headers,
        files={"file": ("mixed.png", io.BytesIO(img_bytes), "image/png")},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["total_workers"] == 3
    assert d2["helmet_count"] == 2
    assert d2["no_helmet_count"] == 1
    assert d2["compliance_percentage"] == 66.67
    assert d2["violation_status"] == "Violation"
    assert d2["alert"] is not None
    assert d2["alert"]["alert_message"] == ALERT_MESSAGE
    assert d2["alert"]["alert_status"] == "Pending"


def test_video_detection_tracking_and_alert_cooldown(test_env, auth_headers, monkeypatch, tmp_path):
    client = test_env["client"]
    mp4_bytes = _make_mp4_bytes(tmp_path, frames=10)

    # Same worker box across all frames -> IoU tracker should count 1 helmet + 1 no-helmet worker
    _mock_ready_model(
        monkeypatch,
        lambda _frame: [
            RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.90, x1=20, y1=20, x2=90, y2=110),
            RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.88, x1=150, y1=20, x2=230, y2=110),
        ],
    )

    resp = client.post(
        "/api/detection/video",
        headers=auth_headers,
        files={"file": ("site.mp4", io.BytesIO(mp4_bytes), "video/mp4")},
        data={"frame_skip": "2"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_workers"] == 2
    assert data["helmet_count"] == 1
    assert data["no_helmet_count"] == 1
    assert data["compliance_percentage"] == 50.0
    assert data["violation_status"] == "Violation"
    assert data["frames_processed"] == 5
    # 1-second video with 5s cooldown -> exactly 1 alert, not 5 duplicates!
    assert data["alerts_created"] == 1
    assert data["processed_video_url"].endswith(".mp4")

    vid_dl = client.get(data["processed_video_url"], headers=auth_headers)
    assert vid_dl.status_code == 200
    assert len(vid_dl.content) > 0


def test_live_detection_cooldown_and_alert_status_transitions(test_env, auth_headers, monkeypatch):
    client = test_env["client"]
    frame_bytes = _make_jpeg_bytes()

    _mock_ready_model(
        monkeypatch,
        lambda _frame: [
            RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.87, x1=50, y1=40, x2=150, y2=160),
        ],
    )

    # Frame 1 & Frame 2 build confirmation streak (default live_violation_confirm_frames=3)
    f0 = client.post(
        "/api/detection/live",
        headers=auth_headers,
        files={"file": ("frame.jpg", io.BytesIO(frame_bytes), "image/jpeg")},
        data={"session_id": "cam-session-1"},
    )
    assert f0.status_code == 200
    assert f0.json()["alert_created"] is False
    # Frame 1 has only 1 observation (< track_min_observations=2), so it is Uncertain, never Compliant!
    assert f0.json()["violation_status"] == "Uncertain"
    assert f0.json()["uncertain_count"] == 1
    assert f0.json()["warning_active"] is False

    f_mid = client.post(
        "/api/detection/live",
        headers=auth_headers,
        files={"file": ("frame.jpg", io.BytesIO(frame_bytes), "image/jpeg")},
        data={"session_id": "cam-session-1"},
    )
    assert f_mid.status_code == 200
    assert f_mid.json()["alert_created"] is False
    assert f_mid.json()["no_helmet_count"] == 1
    assert f_mid.json()["warning_active"] is True

    # Frame 3 confirms sustained No-Helmet violation -> creates record & alert
    f1 = client.post(
        "/api/detection/live",
        headers=auth_headers,
        files={"file": ("frame.jpg", io.BytesIO(frame_bytes), "image/jpeg")},
        data={"session_id": "cam-session-1"},
    )
    assert f1.status_code == 200
    j1 = f1.json()
    assert j1["warning_active"] is True
    assert j1["alert_created"] is True
    assert j1["record_saved"] is True
    assert j1["vehicle_detections"] == []
    assert j1["confirmed_no_helmet_count"] == 1
    alert_id = j1["alert"]["id"]

    # Immediate second frame hits cooldown -> still warns live, but NO duplicate alert/record!
    f2 = client.post(
        "/api/detection/live",
        headers=auth_headers,
        files={"file": ("frame.jpg", io.BytesIO(frame_bytes), "image/jpeg")},
        data={"session_id": "cam-session-1"},
    )
    assert f2.status_code == 200
    j2 = f2.json()
    assert j2["warning_active"] is True
    assert j2["alert_created"] is False
    assert j2["cooldown_active"] is True
    assert j2["record_saved"] is False

    # Update alert status: Pending -> Reviewed -> Resolved
    upd1 = client.patch(
        f"/api/alerts/{alert_id}/status",
        headers=auth_headers,
        json={"alert_status": "Reviewed"},
    )
    assert upd1.status_code == 200
    assert upd1.json()["alert_status"] == "Reviewed"

    upd2 = client.patch(
        f"/api/alerts/{alert_id}/status",
        headers=auth_headers,
        json={"alert_status": "Resolved"},
    )
    assert upd2.status_code == 200
    assert upd2.json()["alert_status"] == "Resolved"

    alerts_res = client.get("/api/alerts", headers=auth_headers).json()
    assert alerts_res["total"] == 1
    assert alerts_res["resolved_count"] == 1
    assert alerts_res["pending_count"] == 0


def test_bike_plate_capture_no_vehicle_boxes_and_fine_filing(test_env, auth_headers, monkeypatch):
    client = test_env["client"]
    img_bytes = _make_jpeg_bytes(400, 300)

    # Verify cross-class overlap suppression keeps only higher-confidence detection
    deduped = suppress_overlapping_detections([
        RawDetection(label=LABEL_HELMET, raw_class="With Helmet", confidence=0.42, x1=100, y1=40, x2=180, y2=120),
        RawDetection(label=LABEL_NO_HELMET, raw_class="Without Helmet", confidence=0.88, x1=104, y1=42, x2=178, y2=118),
    ], iou_threshold=0.45)
    assert len(deduped) == 1
    assert deduped[0].label == LABEL_NO_HELMET

    _mock_ready_model(
        monkeypatch,
        lambda _frame: [
            RawDetection(label=LABEL_NO_HELMET, raw_class="Without Helmet", confidence=0.91, x1=150, y1=40, x2=220, y2=120),
        ],
    )
    monkeypatch.setattr(
        vehicle_detector,
        "predict_frame",
        lambda _frame: [
            RawDetection(label="Motorcycle", raw_class="motorcycle", confidence=0.89, x1=80, y1=110, x2=300, y2=270),
        ],
    )
    monkeypatch.setattr(
        plate_detector,
        "predict_region",
        lambda _region: [
            RawDetection(label="License Plate", raw_class="license_plate", confidence=0.93, x1=60, y1=100, x2=160, y2=145),
        ],
    )
    monkeypatch.setattr(plate_ocr, "read_plate", lambda _img: "KA01AB1234")

    resp = client.post(
        "/api/detection/image",
        headers=auth_headers,
        files={"file": ("rider.jpg", io.BytesIO(img_bytes), "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    # Vehicles must NOT be indicated with bounding boxes
    assert data["vehicle_detections"] == []
    assert data["vehicle_count"] == 1
    assert len(data["captured_vehicles"]) == 1
    vc = data["captured_vehicles"][0]
    assert vc["vehicle_type"] == "Motorcycle"
    assert vc["plate_number"] == "KA01AB1234"
    assert vc["plate_crop_source"] == "plate_detector"
    assert vc["fine_status"] == "Pending Review"
    assert vc["alert_id"] == data["alert"]["id"]
    assert vc["cropped_image_url"]

    # Enhanced cropped plate image is served cleanly
    crop_dl = client.get(vc["cropped_image_url"], headers=auth_headers)
    assert crop_dl.status_code == 200
    assert crop_dl.headers["content-type"].startswith("image/")

    # Officer verifies plate number & marks Fine Filed
    patch_resp = client.patch(
        f"/api/vehicles/{vc['id']}",
        headers=auth_headers,
        json={"plate_number": "KA01AB1234", "fine_status": "Fine Filed", "fine_notes": "MG Road Junction"},
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["fine_status"] == "Fine Filed"
    assert updated["fine_notes"] == "MG Road Junction"

    # Filtering by fine_status
    vlist = client.get("/api/vehicles", headers=auth_headers, params={"fine_status": "Fine Filed"}).json()
    assert vlist["total"] == 1
    assert vlist["fine_status_counts"]["Fine Filed"] == 1

    # CSV & JSON exports include plate number and fine status
    v_csv = client.get("/api/vehicles/export", headers=auth_headers, params={"format": "csv"})
    assert v_csv.status_code == 200
    csv_text = v_csv.content.decode("utf-8-sig")
    assert "KA01AB1234" in csv_text
    assert "Fine Filed" in csv_text

    v_json = client.get("/api/vehicles/export", headers=auth_headers, params={"format": "json"})
    assert v_json.status_code == 200
    assert len(v_json.json()) == 1

    # Delete capture
    del_resp = client.delete(f"/api/vehicles/{vc['id']}", headers=auth_headers)
    assert del_resp.status_code == 200
    assert client.get("/api/vehicles", headers=auth_headers).json()["total"] == 0
