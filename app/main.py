from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import jwt
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from app.config import get_settings
from app.schemas import ChatRequest, ChatResponse, OtpRequest, OtpVerify
from app.security import auth
from app.security.audit import audit

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not getattr(app.state, "services", None):  # tests inject their own
        from app.services import build_services
        app.state.services = build_services(get_settings())
    yield


app = FastAPI(title="Secure Banking AI Assistant", version="1.0.0", lifespan=lifespan)


def svc(request: Request):
    return request.app.state.services


def optional_user(request: Request) -> str | None:
    header = request.headers.get("authorization")
    if not header:
        return None
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer":
        raise HTTPException(401, "Invalid authorization header")
    try:
        return auth.decode_jwt(token, svc(request).settings)["sub"]
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid or expired token")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/auth/request-otp")
def request_otp(body: OtpRequest, request: Request):
    s = svc(request)
    with s.session() as db:
        try:
            code = auth.request_otp(db, body.phone, s.settings)
        except auth.AuthError as e:
            raise HTTPException(e.status, str(e))
        audit(db, "auth.otp_requested", None, None)
    resp = {"message": "If this number is registered, an OTP has been sent."}
    if s.settings.env == "dev" and s.settings.expose_otp_in_dev and code:
        resp["dev_otp"] = code  # demo convenience only
    return resp


@app.post("/auth/verify-otp")
def verify_otp(body: OtpVerify, request: Request):
    s = svc(request)
    with s.session() as db:
        try:
            user = auth.verify_otp(db, body.phone, body.otp, s.settings)
        except auth.AuthError as e:
            audit(db, "auth.failed", None, None)
            raise HTTPException(e.status, str(e))
        audit(db, "auth.login", user.id, None)
    return {"access_token": auth.create_jwt(user.id, s.settings), "token_type": "bearer",
            "expires_in": s.settings.jwt_ttl_minutes * 60, "name": user.name}


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request, user_id: str | None = Depends(optional_user)):
    t0 = time.perf_counter()
    sid = body.session_id or uuid.uuid4().hex
    out = svc(request).graph.invoke({"session_id": sid, "user_id": user_id, "message": body.message})
    return ChatResponse(
        reply=out["reply"], session_id=sid, intent=out["intent"], confidence=round(out["confidence"], 3),
        route=out.get("route", ""), citations=out.get("citations", []), escalated=out.get("escalated", False),
        requires_confirmation=out.get("requires_confirmation", False), ticket_id=out.get("ticket_id"),
        latency_ms=int((time.perf_counter() - t0) * 1000))
