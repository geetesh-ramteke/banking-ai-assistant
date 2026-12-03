import pytest
from fastapi.testclient import TestClient

from app.agent.graph import build_graph
from app.config import Settings
from app.db import make_session_factory
from app.main import app
from app.nlu.intent import IntentResult
from app.nlu.sentiment import Sentiment
from app.rag.retriever import Hit
from app.security.pii import PIIMasker
from app.seed import seed
from app.services import Services

KEYWORDS = [  # (substring, intent) -- stand-in for the trained classifier
    ("balance", "check_balance"), ("emi", "emi_due"), ("kyc", "kyc_status"),
    ("block my card", "block_card"), ("block", "block_card"), ("not recognised", "card_payment_not_recognised"),
    ("forex", "card_payment_fee_charged"), ("fee", "card_payment_fee_charged"),
]


class FakeClassifier:
    def predict(self, text):
        t = text.lower()
        for kw, label in KEYWORDS:
            if kw in t:
                return IntentResult(label, 0.95, [(label, 0.95)])
        return IntentResult("age_limit", 0.2, [("age_limit", 0.2)])


class FakeRetriever:
    def search(self, q):
        if "fee" in q.lower() or "forex" in q.lower():
            return [Hit("1", "fees.md", 2, "The forex markup on card payments is 3.5 percent. GST is extra.", 0.9)], False
        return [], True


class FakeLLM:
    available = False


@pytest.fixture
def settings():
    return Settings(env="dev", database_url="sqlite://", jwt_secret="test-secret", expose_otp_in_dev=True)


@pytest.fixture
def client(settings):
    sf = make_session_factory(settings.database_url)
    seed(sf)
    svc = Services(settings=settings, session=sf, classifier=FakeClassifier(), retriever=FakeRetriever(),
                   llm=FakeLLM(), masker=PIIMasker(use_presidio=False), sentiment=Sentiment())
    svc.graph = build_graph(svc)
    app.state.services = svc
    with TestClient(app) as c:
        yield c
    app.state.services = None


def login(client, phone="+919999900001"):
    otp = client.post("/auth/request-otp", json={"phone": phone}).json()["dev_otp"]
    r = client.post("/auth/verify-otp", json={"phone": phone, "otp": otp})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def chat(client, msg, headers=None, sid="s1"):
    r = client.post("/chat", json={"message": msg, "session_id": sid}, headers=headers or {})
    assert r.status_code == 200, r.text
    return r.json()
