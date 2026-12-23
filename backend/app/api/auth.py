"""Admin authentication routes."""

from typing import Dict

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_admin, get_current_token_payload
from app.core.security import token_revocation_store
from app.database.connection import get_db
from app.models.admin import Admin
from app.schemas.auth import AdminResponse, LoginRequest, LogoutResponse, TokenResponse
from app.services.auth_service import authenticate_admin, issue_admin_token

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    admin = authenticate_admin(db, payload.username, payload.password)
    if admin is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username/email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token, expires_in = issue_admin_token(admin)
    return TokenResponse(
        access_token=token,
        expires_in=expires_in,
        admin=AdminResponse.model_validate(admin),
    )


@router.post("/logout", response_model=LogoutResponse)
def logout(
    payload: Dict = Depends(get_current_token_payload),
    _admin: Admin = Depends(get_current_admin),
) -> LogoutResponse:
    jti = payload.get("jti")
    exp = float(payload.get("exp", 0))
    if jti:
        token_revocation_store.revoke(str(jti), exp)
    return LogoutResponse(message="Logged out successfully.")


@router.get("/me", response_model=AdminResponse)
def get_me(current_admin: Admin = Depends(get_current_admin)) -> AdminResponse:
    if current_admin.created_at is None:
        from app.models.admin import utc_now_naive
        current_admin.created_at = utc_now_naive()
    return AdminResponse.model_validate(current_admin)
