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


def test_bulk_delete_alert_delete_and_json_csv_exports(test_env, auth_headers):
    client = test_env["client"]
    r1_id, r2_id, r3_id = _seed_records(test_env["session_factory"])

    # Reports JSON export
    json_rep = client.get("/api/reports/export", headers=auth_headers, params={"format": "json"})
    assert json_rep.status_code == 200
    assert "application/json" in json_rep.headers["content-type"]
    rep_data = json_rep.json()
    assert rep_data["summary"]["total_detections"] == 3
    assert len(rep_data["records"]) == 3

    # Alerts CSV & JSON export
    alerts_csv = client.get("/api/alerts/export", headers=auth_headers, params={"format": "csv"})
    assert alerts_csv.status_code == 200
    assert "text/csv" in alerts_csv.headers["content-type"]
    assert "Alert ID" in alerts_csv.content.decode("utf-8-sig")

    alerts_json = client.get("/api/alerts/export", headers=auth_headers, params={"format": "json"})
    assert alerts_json.status_code == 200
    alerts_list = alerts_json.json()
    assert len(alerts_list) == 2

    # Delete a single alert without deleting its parent detection record
    first_alert_id = alerts_list[0]["id"]
    del_alert = client.delete(f"/api/alerts/{first_alert_id}", headers=auth_headers)
    assert del_alert.status_code == 200
    assert client.get("/api/alerts", headers=auth_headers).json()["total"] == 1

    # Clear remaining alerts
    clear_alerts = client.delete("/api/alerts", headers=auth_headers)
    assert clear_alerts.status_code == 200
    assert clear_alerts.json()["deleted_count"] == 1
    assert client.get("/api/alerts", headers=auth_headers).json()["total"] == 0

    # Bulk delete selected history records
    bulk = client.post(
        "/api/detection/history/bulk-delete",
        headers=auth_headers,
        json={"ids": [r1_id, r2_id]},
    )
    assert bulk.status_code == 200
    assert bulk.json()["deleted_count"] == 2
    assert client.get("/api/detection/history", headers=auth_headers).json()["total"] == 1

    # Clear filtered/all remaining history records
    clear_hist = client.delete("/api/detection/history", headers=auth_headers)
    assert clear_hist.status_code == 200
    assert clear_hist.json()["deleted_count"] == 1
    assert client.get("/api/detection/history", headers=auth_headers).json()["total"] == 0
    assert client.get(f"/api/detection/history/{r3_id}", headers=auth_headers).status_code == 404
