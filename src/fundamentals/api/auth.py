"""Single-user JWT auth.

Login is by email only, per the product decision: the app is bound to
127.0.0.1 and provisioned for exactly one configured email. The email check
is identification, not authentication — AUTH_PASSWORD_HASH exists in config
for when a real password step is wanted (argon2-cffi is already installed).

Any JWT whose `sub` is not the configured email is rejected. There is no
signup, no user table, no reset flow — nothing to enumerate or abuse.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, EmailStr

from ..config import settings

ALGORITHM = "HS256"
_bearer = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    email: EmailStr


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int


def issue_token(email: str) -> TokenResponse:
    settings.require("jwt_secret", "auth_email")
    if email.strip().lower() != settings.auth_email.strip().lower():
        # Same error as a malformed attempt — don't confirm which emails exist.
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authorized")
    ttl = settings.jwt_access_ttl_minutes
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {"sub": settings.auth_email, "iat": now, "exp": now + timedelta(minutes=ttl)},
        settings.jwt_secret,
        algorithm=ALGORITHM,
    )
    return TokenResponse(access_token=token, expires_in_minutes=ttl)


def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> str:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token")
    try:
        payload = jwt.decode(
            creds.credentials, settings.jwt_secret, algorithms=[ALGORITHM]
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid token")
    sub = str(payload.get("sub", ""))
    if sub.strip().lower() != settings.auth_email.strip().lower():
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authorized")
    return sub
