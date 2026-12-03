"""Seed demo customers. Run: python -m app.seed"""
from decimal import Decimal

from sqlalchemy import select

from app.config import get_settings
from app.db import Account, Card, Loan, User, make_session_factory


def seed(session_factory) -> None:
    with session_factory() as db:
        if db.scalar(select(User).limit(1)):
            return
        db.add_all([
            User(id="U1001", phone="+919999900001", name="Asha Rao", kyc_status="VERIFIED"),
            User(id="U1002", phone="+919999900002", name="Ravi Menon", kyc_status="PENDING",
                 kyc_note="Address proof pending upload"),
            Account(id="A1", user_id="U1001", account_number="500100200301", type="Savings", balance=Decimal("45210.50")),
            Account(id="A2", user_id="U1002", account_number="500100200302", type="Savings", balance=Decimal("1280.00")),
            Card(id="C1", user_id="U1001", last4="4821", type="Debit"),
            Card(id="C2", user_id="U1001", last4="7733", type="Credit"),
            Card(id="C3", user_id="U1002", last4="9910", type="Debit"),
            Loan(id="L1", user_id="U1001", product="Personal Loan", emi_amount=Decimal("8450.00"),
                 next_due_date="2026-12-05", emis_remaining=14, outstanding=Decimal("112340.00")),
        ])
        db.commit()


if __name__ == "__main__":
    seed(make_session_factory(get_settings().database_url))
    print("Seeded demo data.")
