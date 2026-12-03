"""Banking tools. Every query is scoped by user_id taken from the verified JWT --
never from the message text or from the LLM -- so cross-account access is structurally impossible."""
from __future__ import annotations

import uuid
from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import Account, Card, Loan, PendingAction, User, utcnow


class ToolError(Exception):
    pass


def get_balances(db: Session, user_id: str) -> list[dict]:
    rows = db.scalars(select(Account).where(Account.user_id == user_id)).all()
    return [{"type": a.type, "last4": a.account_number[-4:], "balance": a.balance} for a in rows]


def list_cards(db: Session, user_id: str, active_only: bool = False) -> list[Card]:
    q = select(Card).where(Card.user_id == user_id)
    if active_only:
        q = q.where(Card.status == "ACTIVE")
    return list(db.scalars(q).all())


def get_emi(db: Session, user_id: str) -> list[Loan]:
    return list(db.scalars(select(Loan).where(Loan.user_id == user_id)).all())


def get_kyc(db: Session, user_id: str) -> User:
    user = db.get(User, user_id)
    if not user:
        raise ToolError("user not found")
    return user


def owned_identifiers(db: Session, user_id: str) -> set[str]:
    ids = {user_id}
    ids |= {a.account_number for a in db.scalars(select(Account).where(Account.user_id == user_id))}
    ids |= {a.id for a in db.scalars(select(Account).where(Account.user_id == user_id))}
    return ids


def create_pending(db: Session, user_id: str, session_id: str, action: str, params: dict,
                   settings: Settings) -> PendingAction:
    # supersede older pending actions in this session
    for old in db.scalars(select(PendingAction).where(
            PendingAction.user_id == user_id, PendingAction.session_id == session_id,
            PendingAction.status == "pending")):
        old.status = "superseded"
    p = PendingAction(id=uuid.uuid4().hex, user_id=user_id, session_id=session_id, action=action,
                      params=params, expires_at=utcnow() + timedelta(seconds=settings.confirm_ttl_seconds))
    db.add(p)
    db.commit()
    return p


def get_pending(db: Session, user_id: str, session_id: str) -> PendingAction | None:
    # bound to BOTH user and session: a hijacked session id alone is useless
    return db.scalar(select(PendingAction).where(
        PendingAction.user_id == user_id, PendingAction.session_id == session_id,
        PendingAction.status == "pending", PendingAction.expires_at > utcnow()))


def execute_block_card(db: Session, user_id: str, card_id: str) -> Card:
    card = db.scalar(select(Card).where(Card.id == card_id, Card.user_id == user_id))
    if not card:
        raise ToolError("card not found for this customer")
    card.status = "BLOCKED"
    db.commit()
    return card
