"""Password hashing (bcrypt) and JWT token creation/validation/revocation."""

from datetime import datetime, timedelta, timezone
import threading
import uuid
from typing import Any, Dict, Optional

import bcrypt
import jwt
from jwt import InvalidTokenError

from app.core.config import get_settings


class TokenRevocationStore:
    """Thread-safe in-memory JTI revocation registry with automatic expiry cleanup.

    For multi-worker production deployments, back this store with Redis or a database table.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._revoked: Dict[str, float] = {}

    def revoke(self, jti: str, expires_at_ts: float) -> None:
        now_ts = datetime.now(timezone.utc).timestamp()
        with self._lock:
            self._cleanup_locked(now_ts)
            self._revoked[jti] = expires_at_ts

    def is_revoked(self, jti: str) -> bool:
        now_ts = datetime.now(timezone.utc).timestamp()
        with self._lock:
            self._cleanup_locked(now_ts)
            return jti in self._revoked

    def clear(self) -> None:
        with self._lock:
            self._revoked.clear()

    def _cleanup_locked(self, now_ts: float) -> None:
        expired = [k for k, exp in self._revoked.items() if exp <= now_ts]
        for key in expired:
            del self._revoked[key]


token_revocation_store = TokenRevocationStore()


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > 72:
        raise ValueError("Password must be at most 72 bytes long.")
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password_bytes, salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        password_bytes = plain_password.encode("utf-8")
        if len(password_bytes) > 72:
            return False
        return bcrypt.checkpw(password_bytes, hashed_password.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def create_access_token(
    subject: str,
    username: str,
    expires_delta: Optional[timedelta] = None,
) -> tuple[str, int, str]:
    """Create a signed JWT access token. Returns (token, expires_in_seconds, jti)."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    delta = expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    expire = now + delta
    jti = uuid.uuid4().hex

    payload: Dict[str, Any] = {
        "sub": str(subject),
        "username": username,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
        "type": "access",
    }
    token = jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)
    return token, int(delta.total_seconds()), jti


def decode_access_token(token: str) -> Dict[str, Any]:
    """Decode and validate a JWT access token and check revocation status."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp", "jti"]},
        )
    except InvalidTokenError as exc:
        raise ValueError(f"Invalid or expired token: {exc}") from exc

    if payload.get("type") != "access":
        raise ValueError("Invalid token type.")

    jti = payload.get("jti", "")
    if token_revocation_store.is_revoked(jti):
        raise ValueError("Token has been revoked.")

    return payload
