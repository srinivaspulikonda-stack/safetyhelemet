"""Pytest fixtures using an isolated temporary SQLite database and temp storage dirs.

Note: Production/runtime defaults strictly to MySQL (DATABASE_URL in backend/.env).
Tests isolate state cleanly without altering user files or database servers.
"""

from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.security import hash_password, token_revocation_store
from app.database.base import Base
from app.database.connection import get_db
from app.main import create_app
from app.models import Admin
from app.services.alert_service import live_cooldown_tracker
from app.services.detection_service import live_violation_confirmer
from app.services.vehicle_service import vehicle_cooldown_tracker


@pytest.fixture()
def test_env(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test_safety_helmet.db"
    upload_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    missing_model = tmp_path / "models" / "best.pt"
    upload_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    monkeypatch.setattr(settings, "processed_dir", processed_dir)
    monkeypatch.setattr(settings, "model_path", str(missing_model))

    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection, _record):
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    # Seed test admin
    seed_db = TestingSessionLocal()
    try:
        seed_db.add(
            Admin(
                username="admin",
                email="admin@safetyhelmet.local",
                hashed_password=hash_password("Admin@12345"),
            )
        )
        seed_db.commit()
    finally:
        seed_db.close()

    token_revocation_store.clear()
    live_cooldown_tracker.clear()
    live_violation_confirmer.clear()
    vehicle_cooldown_tracker.clear()

    app = create_app()

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app) as client:
        yield {
            "client": client,
            "session_factory": TestingSessionLocal,
            "upload_dir": upload_dir,
            "processed_dir": processed_dir,
        }

    engine.dispose()


@pytest.fixture()
def auth_headers(test_env):
    client = test_env["client"]
    resp = client.post("/api/auth/login", json={"username": "admin", "password": "Admin@12345"})
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
