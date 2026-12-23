"""Dashboard aggregations, history search/filter/delete, reports, and CSV export tests."""

from datetime import datetime, timedelta, timezone

from app.core.constants import ALERT_MESSAGE, AlertStatus, DetectionType, ViolationStatus
from app.models import DetectionRecord, SafetyAlert


def _seed_records(session_factory):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    db = session_factory()
    try:
        r1 = DetectionRecord(
            detection_type=DetectionType.IMAGE.value,
            total_workers=4,
            helmet_count=4,
            no_helmet_count=0,
            compliance_percentage=100.0,
            violation_status=ViolationStatus.COMPLIANT.value,
            created_at=now - timedelta(days=2),
        )
        r2 = DetectionRecord(
            detection_type=DetectionType.VIDEO.value,
            total_workers=6,
            helmet_count=4,
            no_helmet_count=2,
            compliance_percentage=66.67,
            violation_status=ViolationStatus.VIOLATION.value,
            created_at=now - timedelta(days=1),
        )
        r3 = DetectionRecord(
            detection_type=DetectionType.LIVE_CAMERA.value,
            total_workers=2,
            helmet_count=1,
            no_helmet_count=1,
            compliance_percentage=50.0,
            violation_status=ViolationStatus.VIOLATION.value,
            created_at=now,
        )
        db.add_all([r1, r2, r3])
        db.flush()

        db.add_all([
            SafetyAlert(
                detection_id=r2.id,
                alert_message=ALERT_MESSAGE,
                alert_status=AlertStatus.PENDING.value,
                created_at=now - timedelta(days=1),
            ),
            SafetyAlert(
                detection_id=r3.id,
                alert_message=ALERT_MESSAGE,
                alert_status=AlertStatus.REVIEWED.value,
                created_at=now,
            ),
        ])
        db.commit()
        return r1.id, r2.id, r3.id
    finally:
        db.close()


def test_dashboard_stats_empty_state(test_env, auth_headers):
    client = test_env["client"]
    stats = client.get("/api/dashboard/statistics", headers=auth_headers).json()
    assert stats["total_detections"] == 0
    assert stats["total_workers_detected"] == 0
    assert stats["safety_compliance_percentage"] == 0.0
    assert len(stats["daily_violations"]) == 7
    assert len(stats["weekly_statistics"]) == 4


def test_dashboard_history_reports_and_csv(test_env, auth_headers):
    client = test_env["client"]
    r1_id, r2_id, _r3_id = _seed_records(test_env["session_factory"])

    # Dashboard KPIs: total workers = 12, helmet = 9, no helmet = 3 => 75.0%
    stats = client.get("/api/dashboard/statistics", headers=auth_headers).json()
    assert stats["total_detections"] == 3
    assert stats["total_workers_detected"] == 12
    assert stats["total_helmet_detections"] == 9
    assert stats["total_no_helmet_detections"] == 3
    assert stats["total_safety_violations"] == 2
    assert stats["pending_alerts_count"] == 1
    assert stats["safety_compliance_percentage"] == 75.0

    activity = client.get("/api/dashboard/recent-activity", headers=auth_headers).json()
    assert len(activity["recent_detections"]) == 3
    assert len(activity["recent_alerts"]) == 2

    # History filters
    video_hist = client.get(
        "/api/detection/history",
        headers=auth_headers,
        params={"detection_type": "Video"},
    ).json()
    assert video_hist["total"] == 1
    assert video_hist["items"][0]["id"] == r2_id

    detail = client.get(f"/api/detection/history/{r2_id}", headers=auth_headers).json()
    assert len(detail["alerts"]) == 1

    # Reports summary + daily/weekly/monthly
    summary = client.get("/api/reports/summary", headers=auth_headers).json()
    assert summary["total_detections"] == 3
    assert summary["image_detections"] == 1
    assert summary["video_detections"] == 1
    assert summary["live_detections"] == 1
    assert summary["safety_compliance_percentage"] == 75.0

    assert len(client.get("/api/reports/daily", headers=auth_headers).json()["items"]) == 3
    assert len(client.get("/api/reports/weekly", headers=auth_headers).json()["items"]) >= 1
    assert len(client.get("/api/reports/monthly", headers=auth_headers).json()["items"]) >= 1

    # CSV export
    csv_resp = client.get("/api/reports/export", headers=auth_headers)
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    csv_body = csv_resp.content.decode("utf-8-sig")
    assert "Detection ID" in csv_body
    assert "Video" in csv_body
    assert "Live Camera" in csv_body

    # Delete record cascades alerts cleanly
    del_resp = client.delete(f"/api/detection/history/{r2_id}", headers=auth_headers)
    assert del_resp.status_code == 200
    assert client.get(f"/api/detection/history/{r2_id}", headers=auth_headers).status_code == 404

    alerts_after = client.get("/api/alerts", headers=auth_headers).json()
    assert alerts_after["total"] == 1

    # Path traversal blocked on media endpoint
    traversal = client.get("/api/files/processed/..%5C..%5C.env", headers=auth_headers)
    assert traversal.status_code in (400, 403, 404)

    # Sanity check remaining record
    assert client.get(f"/api/detection/history/{r1_id}", headers=auth_headers).status_code == 200
