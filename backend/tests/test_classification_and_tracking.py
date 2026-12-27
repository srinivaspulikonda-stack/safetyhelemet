"""Comprehensive tests for 3-state classification, safe tie-breaking, ByteTrackLite,
per-worker alerts, DetectionEvent persistence, invalid frames, and model evaluation math.
"""

import io
from pathlib import Path
import sys

import cv2
import numpy as np

from app.core.config import get_settings
from app.core.constants import LABEL_HELMET, LABEL_NO_HELMET, LABEL_UNCERTAIN
from app.services.detector import (
    ByteTrackLite,
    RawDetection,
    SimpleIoUTracker,
    _TrackState,
    calculate_compliance,
    classify_single_detection,
    fuse_ensemble_detections,
    helmet_detector,
    map_class_names,
    resolve_overlapping_detections,
)

TRAINING_DIR = Path(__file__).resolve().parents[2] / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))


def _make_jpeg_bytes(width: int = 320, height: int = 240) -> bytes:
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _mock_ready_model(monkeypatch, predictor):
    monkeypatch.setattr(
        helmet_detector,
        "get_status",
        lambda: {
            "model_configured": True,
            "model_path": "backend/models/best.pt",
            "secondary_model_configured": False,
            "secondary_model_path": "models/hardhat_s.pt",
            "enable_secondary_ensemble": False,
            "device": "cpu",
            "tracker_type": "bytetrack",
            "recommended_live_interval_ms": 400,
            "classification_thresholds": {},
            "class_names": {"0": "With Helmet", "1": "Without Helmet"},
            "mapped_helmet_classes": ["With Helmet"],
            "mapped_no_helmet_classes": ["Without Helmet"],
            "unmapped_classes": [],
            "load_error": None,
            "message": "YOLO model loaded and ready on CPU.",
            "instructions": [],
        },
    )
    monkeypatch.setattr(
        helmet_detector,
        "predict_frame",
        lambda frame, imgsz=None, for_tracking=False: predictor(frame),
    )


def test_class_mapping_rejects_generic_hat_alias():
    cls_map, mh, mnh, unmapped = map_class_names({0: "With Helmet", 1: "Without Helmet", 2: "hat"})
    assert cls_map == {0: LABEL_HELMET, 1: LABEL_NO_HELMET}
    assert mh == ["With Helmet"]
    assert mnh == ["Without Helmet"]
    assert unmapped == ["hat"]


def test_three_state_classification_thresholds():
    # High-confidence Helmet -> Helmet
    d_h = classify_single_detection(
        RawDetection(label=LABEL_HELMET, raw_class="With Helmet", confidence=0.82, x1=0, y1=0, x2=50, y2=50),
        helmet_min_conf=0.55,
        no_helmet_min_conf=0.40,
        uncertain_min_conf=0.28,
    )
    assert d_h is not None and d_h.label == LABEL_HELMET

    # Borderline Helmet (e.g. dark hair false positive 0.32) -> Uncertain, NEVER Helmet!
    d_border = classify_single_detection(
        RawDetection(label=LABEL_HELMET, raw_class="With Helmet", confidence=0.32, x1=0, y1=0, x2=50, y2=50),
        helmet_min_conf=0.55,
        no_helmet_min_conf=0.40,
        uncertain_min_conf=0.28,
    )
    assert d_border is not None and d_border.label == LABEL_UNCERTAIN

    # High-confidence No Helmet -> No Helmet
    d_nh = classify_single_detection(
        RawDetection(label=LABEL_NO_HELMET, raw_class="Without Helmet", confidence=0.61, x1=0, y1=0, x2=50, y2=50),
        helmet_min_conf=0.55,
        no_helmet_min_conf=0.40,
        uncertain_min_conf=0.28,
    )
    assert d_nh is not None and d_nh.label == LABEL_NO_HELMET

    # Very weak noise (< uncertain_min_conf) -> dropped
    d_noise = classify_single_detection(
        RawDetection(label=LABEL_HELMET, raw_class="With Helmet", confidence=0.18, x1=0, y1=0, x2=50, y2=50),
        helmet_min_conf=0.55,
        no_helmet_min_conf=0.40,
        uncertain_min_conf=0.28,
    )
    assert d_noise is None


def test_equal_vote_tie_returns_uncertain_never_helmet():
    for tracker_cls in (ByteTrackLite, SimpleIoUTracker):
        tracker = tracker_cls(min_observations=2, min_vote_ratio=0.60, confirm_margin=0.15)
        box = dict(x1=50, y1=50, x2=150, y2=150)

        out1 = tracker.update([RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.80, **box)], 1, timestamp=1.0)
        assert out1[0].label == LABEL_UNCERTAIN  # Insufficient evidence (1 < 2)

        # Equal weight 1 Helmet (0.80) vs 1 No Helmet (0.80) -> MUST be Uncertain, NEVER Helmet!
        out2 = tracker.update([RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.80, **box)], 2, timestamp=1.4)
        assert out2[0].label == LABEL_UNCERTAIN

        tid = out2[0].track_id
        assert tracker.all_tracks[tid].majority_label == LABEL_UNCERTAIN
        assert tracker.summary_counts() == (1, 0, 0, 1)


def test_track_state_vote_decay_and_window():
    st = _TrackState(
        track_id=1,
        box=(0, 0, 100, 100),
        label=LABEL_UNCERTAIN,
        last_seen_frame=0,
        last_seen_ts=0.0,
        min_observations=2,
        vote_window=5,
        vote_decay_seconds=3.0,
    )
    st.record_observation(1, 0.0, LABEL_HELMET, 0.90)
    st.record_observation(2, 0.5, LABEL_HELMET, 0.90)
    assert st.stable_label() == LABEL_HELMET

    # After 10 seconds (> vote_decay_seconds=3.0), old Helmet votes expire
    st.record_observation(10, 10.0, LABEL_NO_HELMET, 0.85)
    assert st.helmet_votes == 0
    assert st.no_helmet_votes == 1
    assert st.stable_label() == LABEL_UNCERTAIN  # Only 1 fresh vote

    st.record_observation(11, 10.4, LABEL_NO_HELMET, 0.85)
    assert st.stable_label() == LABEL_NO_HELMET


def test_tracking_id_separation_and_consecutive_frame_stability():
    tracker = ByteTrackLite(min_observations=2, vote_window=7, min_vote_ratio=0.60, confirm_margin=0.15)
    worker_a = dict(x1=10, y1=10, x2=90, y2=120)
    worker_b = dict(x1=200, y1=10, x2=290, y2=120)

    # 3 strong frames: Worker A = Helmet, Worker B = No Helmet
    id_a = id_b = None
    for f in range(3):
        out = tracker.update(
            [
                RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.88, **worker_a),
                RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.86, **worker_b),
            ],
            f,
            timestamp=f * 0.4,
        )
        assert len(out) == 2
        by_x = sorted(out, key=lambda d: d.x1)
        id_a, id_b = by_x[0].track_id, by_x[1].track_id
        assert id_a != id_b

    # Single weak opposing prediction on Worker B must NOT flip Worker B to Helmet
    out_flicker = tracker.update(
        [
            RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.88, **worker_a),
            RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.56, **worker_b),
        ],
        3,
        timestamp=1.2,
    )
    by_id = {d.track_id: d for d in out_flicker}
    assert by_id[id_a].label == LABEL_HELMET
    assert by_id[id_b].label == LABEL_NO_HELMET  # Stable!

    # Total tracks strictly 2 (no duplicates, independent voting)
    assert tracker.summary_counts() == (2, 1, 1, 0)


def test_bytetrack_stage2_recovers_low_conf_track_without_duplicate():
    tracker = ByteTrackLite(high_conf_threshold=0.45, low_conf_threshold=0.20, uncertain_min_conf=0.28, min_observations=2)
    box = dict(x1=40, y1=40, x2=120, y2=140)
    o1 = tracker.update([RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.85, **box)], 0, timestamp=0.0)
    tid = o1[0].track_id
    # Temporary blur/occlusion drops confidence to 0.23 -> Stage 2 recovers same track_id
    o2 = tracker.update([RawDetection(label=LABEL_UNCERTAIN, raw_class="No Helmet", confidence=0.23, **box)], 1, timestamp=0.4)
    assert len(o2) == 1
    assert o2[0].track_id == tid
    # Noise box far away at 0.22 MUST NOT spawn a brand-new track
    o3 = tracker.update(
        [
            RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.85, **box),
            RawDetection(label=LABEL_UNCERTAIN, raw_class="Helmet", confidence=0.22, x1=250, y1=200, x2=300, y2=260),
        ],
        2,
        timestamp=0.8,
    )
    assert len(o3) == 1
    assert o3[0].track_id == tid
    assert len(tracker.all_tracks) == 1


def test_duplicate_and_conflict_suppression_plus_honest_fusion():
    # Close opposing classes (0.32 Helmet vs 0.21 No Helmet) -> Uncertain conflict!
    fused = fuse_ensemble_detections(
        [RawDetection(label=LABEL_HELMET, raw_class="Hardhat", confidence=0.32, x1=100, y1=40, x2=180, y2=120)],
        [RawDetection(label=LABEL_NO_HELMET, raw_class="NO-Hardhat", confidence=0.21, x1=102, y1=42, x2=178, y2=118)],
        helmet_min_conf=0.55,
        no_helmet_min_conf=0.40,
        uncertain_min_conf=0.28,
        conflict_margin=0.15,
    )
    assert len(fused) == 1
    assert fused[0].label == LABEL_UNCERTAIN
    assert fused[0].conflict is True

    # Agreement MUST NOT inflate confidence beyond the stronger detector
    agreed = fuse_ensemble_detections(
        [RawDetection(label=LABEL_HELMET, raw_class="Hardhat", confidence=0.60, x1=100, y1=40, x2=180, y2=120)],
        [RawDetection(label=LABEL_HELMET, raw_class="Hardhat", confidence=0.70, x1=101, y1=41, x2=179, y2=119)],
        helmet_min_conf=0.55,
    )
    assert len(agreed) == 1
    assert agreed[0].label == LABEL_HELMET
    assert agreed[0].confidence == 0.65  # Exact arithmetic mean, not inflated!

    # Same-class duplicate suppression keeps higher-confidence box
    dedup = resolve_overlapping_detections([
        RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.72, x1=50, y1=50, x2=150, y2=150),
        RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.89, x1=52, y1=52, x2=148, y2=148),
    ])
    assert len(dedup) == 1
    assert dedup[0].confidence == 0.89


def test_compliance_excludes_uncertain_from_safe_count():
    # 1 Helmet + 1 Uncertain = 50% (NOT 100%!)
    assert calculate_compliance(1, 2) == 50.0
    assert calculate_compliance(0, 1) == 0.0
    assert calculate_compliance(0, 0) == 0.0


def test_uncertain_live_and_image_detections_never_create_alerts(test_env, auth_headers, monkeypatch):
    client = test_env["client"]
    img_bytes = _make_jpeg_bytes()

    _mock_ready_model(
        monkeypatch,
        lambda _frame: [
            RawDetection(label=LABEL_UNCERTAIN, raw_class="With Helmet", raw_label=LABEL_HELMET, confidence=0.35, x1=40, y1=40, x2=130, y2=150, conflict=True),
        ],
    )

    r_img = client.post(
        "/api/detection/image",
        headers=auth_headers,
        files={"file": ("ambiguous.jpg", io.BytesIO(img_bytes), "image/jpeg")},
    )
    assert r_img.status_code == 200
    j_img = r_img.json()
    assert j_img["violation_status"] == "Uncertain"
    assert j_img["uncertain_count"] == 1
    assert j_img["helmet_count"] == 0
    assert j_img["compliance_percentage"] == 0.0
    assert j_img["alert"] is None

    # DetectionEvent row recorded as Uncertain with no alert link
    evts = client.get(f"/api/detection/events?detection_id={j_img['id']}", headers=auth_headers).json()
    assert evts["total"] == 1
    assert evts["items"][0]["detection_class"] == LABEL_UNCERTAIN
    assert evts["items"][0]["alert_id"] is None

    # 4 consecutive Uncertain live frames must NEVER fire a red alarm or alert
    for _ in range(4):
        rl = client.post(
            "/api/detection/live",
            headers=auth_headers,
            files={"file": ("f.jpg", io.BytesIO(img_bytes), "image/jpeg")},
            data={"session_id": "uncertain-cam", "camera_id": "gate-a"},
        )
        assert rl.status_code == 200
        jl = rl.json()
        assert jl["violation_status"] == "Uncertain"
        assert jl["warning_active"] is False
        assert jl["alert_created"] is False


def test_per_worker_live_alerts_do_not_suppress_second_violator(test_env, auth_headers, monkeypatch):
    client = test_env["client"]
    frame_bytes = _make_jpeg_bytes()
    monkeypatch.setattr(get_settings(), "live_violation_confirm_frames", 2)

    state = {"dets": [RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.88, x1=10, y1=20, x2=90, y2=120)]}
    _mock_ready_model(monkeypatch, lambda _frame: state["dets"])

    # Worker #1 confirmed on frame 2 -> alert #1
    client.post("/api/detection/live", headers=auth_headers, files={"file": ("f.jpg", io.BytesIO(frame_bytes), "image/jpeg")}, data={"session_id": "s-multi", "camera_id": "cam-north"})
    r2 = client.post("/api/detection/live", headers=auth_headers, files={"file": ("f.jpg", io.BytesIO(frame_bytes), "image/jpeg")}, data={"session_id": "s-multi", "camera_id": "cam-north"})
    assert r2.json()["alert_created"] is True

    # Worker #2 enters frame without a helmet -> MUST generate alert #2 immediately upon confirmation!
    state["dets"] = [
        RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.88, x1=10, y1=20, x2=90, y2=120),
        RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.90, x1=200, y1=20, x2=290, y2=120),
    ]
    client.post("/api/detection/live", headers=auth_headers, files={"file": ("f.jpg", io.BytesIO(frame_bytes), "image/jpeg")}, data={"session_id": "s-multi", "camera_id": "cam-north"})
    r4 = client.post("/api/detection/live", headers=auth_headers, files={"file": ("f.jpg", io.BytesIO(frame_bytes), "image/jpeg")}, data={"session_id": "s-multi", "camera_id": "cam-north"})
    assert r4.json()["alert_created"] is True

    # Same 2 workers remain -> cooldown suppresses duplicates
    r5 = client.post("/api/detection/live", headers=auth_headers, files={"file": ("f.jpg", io.BytesIO(frame_bytes), "image/jpeg")}, data={"session_id": "s-multi", "camera_id": "cam-north"})
    assert r5.json()["alert_created"] is False
    assert r5.json()["cooldown_active"] is True

    # Reset clears session cleanly
    rst = client.post("/api/detection/live/reset", headers=auth_headers, json={"session_id": "s-multi"})
    assert rst.status_code == 200
    assert rst.json()["cleared"] is True


def test_invalid_camera_frame_and_health_database_status(test_env, auth_headers, monkeypatch):
    client = test_env["client"]

    # Health includes live database connectivity
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["database"] == "connected"

    _mock_ready_model(monkeypatch, lambda _frame: [])

    # Corrupted JPEG bytes -> HTTP 400
    bad = client.post(
        "/api/detection/live",
        headers=auth_headers,
        files={"file": ("bad.jpg", io.BytesIO(b"not-a-valid-image"), "image/jpeg")},
        data={"session_id": "bad-cam"},
    )
    assert bad.status_code == 400

    # Empty upload -> HTTP 400
    empty = client.post(
        "/api/detection/live",
        headers=auth_headers,
        files={"file": ("empty.jpg", io.BytesIO(b""), "image/jpeg")},
        data={"session_id": "bad-cam"},
    )
    assert empty.status_code == 400


def test_evaluate_model_counts_uncertain_separately_from_safe():
    from evaluate_model import BoxItem, evaluate_predictions

    records = [
        {
            "image": "sample1.jpg",
            "gt": [
                BoxItem(label=LABEL_HELMET, confidence=1.0, x1=0, y1=0, x2=50, y2=50),
                BoxItem(label=LABEL_NO_HELMET, confidence=1.0, x1=100, y1=0, x2=150, y2=50),
            ],
            "raw_preds": [
                # True positive Helmet
                RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.80, x1=0, y1=0, x2=50, y2=50),
                # Borderline prediction on No-Helmet person -> Uncertain (NOT TP, NOT false Helmet!)
                RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.35, x1=100, y1=0, x2=150, y2=50),
            ],
        }
    ]
    res = evaluate_predictions(records, helmet_min_conf=0.55, no_helmet_min_conf=0.40, uncertain_min_conf=0.28)
    assert res["per_class"][LABEL_HELMET]["tp"] == 1
    assert res["per_class"][LABEL_NO_HELMET]["uncertain_on_gt"] == 1
    assert res["per_class"][LABEL_NO_HELMET]["tp"] == 0
    assert res["critical_no_helmet_predicted_as_helmet"] == 0
    assert res["confusion_matrix"][LABEL_NO_HELMET][LABEL_UNCERTAIN] == 1


def test_bytetrack_stage3_reassociates_shifted_worker_without_id_jump():
    tracker = ByteTrackLite(min_observations=2, iou_threshold=0.30)
    # Frame 0: worker at x=100..200
    o0 = tracker.update(
        [RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.90, x1=100, y1=50, x2=200, y2=170)],
        0,
        timestamp=0.0,
    )
    tid = o0[0].track_id
    # Frame 1: worker shifts rapidly right (low IoU ~0.16 with frame 0, still within 0.75 * max(w,h))
    o1 = tracker.update(
        [RawDetection(label=LABEL_NO_HELMET, raw_class="No Helmet", confidence=0.90, x1=170, y1=50, x2=270, y2=170)],
        1,
        timestamp=1.0,
    )
    assert len(o1) == 1
    assert o1[0].track_id == tid
    assert len(tracker.all_tracks) == 1


def test_live_db_error_returns_clean_503_not_opaque_500(test_env, auth_headers, monkeypatch):
    from sqlalchemy.exc import OperationalError
    from app.services import detection_service

    client = test_env["client"]
    frame_bytes = _make_jpeg_bytes()
    _mock_ready_model(
        monkeypatch,
        lambda _frame: [RawDetection(label=LABEL_HELMET, raw_class="Helmet", confidence=0.90, x1=20, y1=20, x2=120, y2=140)],
    )

    def _boom(*_args, **_kwargs):
        raise OperationalError("INSERT INTO detection_records", {}, Exception("missing column uncertain_count"))

    monkeypatch.setattr(detection_service, "_record_detection_events", _boom)

    resp = client.post(
        "/api/detection/live",
        headers=auth_headers,
        files={"file": ("f.jpg", io.BytesIO(frame_bytes), "image/jpeg")},
        data={"session_id": "db-err-cam"},
    )
    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "DATABASE_WRITE_FAILED"
    assert "alembic upgrade head" in resp.json()["detail"]["message"]

