from pydantic import BaseModel, Field


class OtpRequest(BaseModel):
    phone: str = Field(min_length=8, max_length=20)


class OtpVerify(BaseModel):
    phone: str
    otp: str = Field(min_length=6, max_length=6)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    session_id: str | None = Field(default=None, max_length=64)


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    intent: str
    confidence: float
    route: str
    citations: list = []
    escalated: bool = False
    requires_confirmation: bool = False
    ticket_id: int | None = None
    latency_ms: int
