from sqlalchemy.orm import Session

from app.db import AuditLog


def audit(db: Session, event: str, user_id: str | None = None, session_id: str | None = None, **detail) -> None:
    """Append-only audit record. `detail` must already be PII-masked."""
    db.add(AuditLog(event=event, user_id=user_id, session_id=session_id, detail=detail))
    db.commit()
