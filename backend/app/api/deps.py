"""Shared API dependencies for database sessions and optional JWT authentication."""

from typing import Dict

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import decode_access_token
from app.database.connection import get_db
from app.models.admin import Admin

bearer_scheme = HTTPBearer(auto_error=False)


def get_current_token_payload(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> Dict:
    settings = get_settings()
    if credentials is None or credentials.scheme.lower() != "bearer":
        if not settings.auth_required:
            return {}
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return decode_access_token(credentials.credentials)
    except ValueError as exc:
        if not settings.auth_required:
            return {}
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_admin(
    payload: Dict = Depends(get_current_token_payload),
    db: Session = Depends(get_db),
) -> Admin:
    settings = get_settings()
    sub = payload.get("sub")
    if sub and str(sub).isdigit():
        admin = db.get(Admin, int(sub))
        if admin is not None:
            return admin

    if not settings.auth_required:
        default_admin = db.execute(select(Admin).order_by(Admin.id.asc()).limit(1)).scalar_one_or_none()
        if default_admin is not None:
            return default_admin
        # Fallback in-memory admin object when DB has no seeded admin row
        return Admin(id=0, username="admin", email="admin@safetyhelmet.local", hashed_password="")

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication credentials were not provided.",
        headers={"WWW-Authenticate": "Bearer"},
    )
