"""Authentication, authorization, JWT validation, and logout revocation tests."""

from app.core.config import get_settings


def test_health_endpoint(test_env):
    resp = test_env["client"].get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_open_access_when_auth_not_required(test_env):
    client = test_env["client"]
    assert get_settings().auth_required is False
    assert client.get("/api/dashboard/statistics").status_code == 200
    assert client.get("/api/detection/model-status").status_code == 200
    assert client.get("/api/alerts").status_code == 200


def test_login_valid_username_and_me(test_env):
    client = test_env["client"]
    resp = client.post("/api/auth/login", json={"username": "admin", "password": "Admin@12345"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["token_type"] == "bearer"
    assert data["access_token"]
    assert data["admin"]["username"] == "admin"
    assert "hashed_password" not in data["admin"]

    me_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {data['access_token']}"})
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "admin@safetyhelmet.local"


def test_login_valid_email(test_env):
    resp = test_env["client"].post(
        "/api/auth/login",
        json={"username": "admin@safetyhelmet.local", "password": "Admin@12345"},
    )
    assert resp.status_code == 200
    assert resp.json()["admin"]["username"] == "admin"


def test_login_invalid_credentials(test_env):
    resp = test_env["client"].post("/api/auth/login", json={"username": "admin", "password": "WrongPassword"})
    assert resp.status_code == 401
    assert "invalid" in resp.json()["detail"].lower()


def test_protected_routes_require_auth(test_env, monkeypatch):
    monkeypatch.setattr(get_settings(), "auth_required", True)
    client = test_env["client"]
    for endpoint in [
        "/api/auth/me",
        "/api/dashboard/statistics",
        "/api/dashboard/recent-activity",
        "/api/detection/model-status",
        "/api/detection/history",
        "/api/alerts",
        "/api/reports/summary",
        "/api/reports/export",
    ]:
        assert client.get(endpoint).status_code == 401


def test_logout_revokes_token(test_env, auth_headers, monkeypatch):
    monkeypatch.setattr(get_settings(), "auth_required", True)
    client = test_env["client"]
    logout_resp = client.post("/api/auth/logout", headers=auth_headers)
    assert logout_resp.status_code == 200

    # Token must now be rejected
    me_after = client.get("/api/auth/me", headers=auth_headers)
    assert me_after.status_code == 401
