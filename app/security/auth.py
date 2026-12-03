"""OTP + JWT authentication."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from datetime import timedelta

import jwt
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import OtpCode, User, utcnow


class AuthError(Exception):
    def __init__(self, message: str, status: int = 401):
        super().__init__(message)
        self.status = status


def normalize_phone(phone: str) -> str:
    return "".join(ch for ch in phone if ch.isdigit() or ch == "+")


def _hash(code: str, phone: str, settings: Settings) -> str:
    return hmac.new(settings.jwt_secret.encode(), f"{phone}:{code}".encode(), hashlib.sha256).hexdigest()


def request_otp(db: Session, phone: str, settings: Settings) -> str | None:
    """Returns the OTP if the phone belongs to a customer, else None.
    Caller must give an identical public response in both cases (no user enumeration)."""
    phone = normalize_phone(phone)
    window = utcnow() - timedelta(minutes=10)
    recent = db.scalar(select(func.count()).select_from(OtpCode)
                       .where(OtpCode.phone == phone, OtpCode.created_at > window))
    if recent >= settings.otp_max_requests_per_10min:
        raise AuthError("Too many OTP requests. Try again later.", 429)
    user = db.scalar(select(User).where(User.phone == phone))
    code = f"{secrets.randbelow(10**6):06d}"
    # Store a record even for unknown phones so rate limits/timing look identical.
    db.add(OtpCode(phone=phone, code_hash=_hash(code, phone, settings),
                   expires_at=utcnow() + timedelta(seconds=settings.otp_ttl_seconds)))
    db.commit()
    return code if user else None


def verify_otp(db: Session, phone: str, code: str, settings: Settings) -> User:
    phone = normalize_phone(phone)
    rec = db.scalar(select(OtpCode).where(OtpCode.phone == phone, OtpCode.used.is_(False))
                    .order_by(OtpCode.id.desc()))
    if not rec or rec.expires_at < utcnow() or rec.attempts >= settings.otp_max_attempts:
        raise AuthError("Invalid or expired OTP")
    rec.attempts += 1
    if not hmac.compare_digest(rec.code_hash, _hash(code, phone, settings)):
        db.commit()
        raise AuthError("Invalid or expired OTP")
    rec.used = True
    user = db.scalar(select(User).where(User.phone == phone))
    db.commit()
    if not user:
        raise AuthError("Invalid or expired OTP")
    return user


def create_jwt(user_id: str, settings: Settings) -> str:
    now = utcnow()
    payload = {"sub": user_id, "iat": now, "exp": now + timedelta(minutes=settings.jwt_ttl_minutes),
               "jti": uuid.uuid4().hex, "scope": "customer"}
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_jwt(token: str, settings: Settings) -> dict:
    return jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm],
                      options={"require": ["exp", "sub"]})
