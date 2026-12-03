import jwt
from tests.conftest import chat, login


def test_otp_flow_and_unknown_phone_is_indistinguishable(client):
    ok = client.post("/auth/request-otp", json={"phone": "+919999900001"}).json()
    unknown = client.post("/auth/request-otp", json={"phone": "+910000000000"}).json()
    assert ok["message"] == unknown["message"]
    assert "dev_otp" in ok and "dev_otp" not in unknown


def test_wrong_otp_rejected(client):
    client.post("/auth/request-otp", json={"phone": "+919999900001"})
    r = client.post("/auth/verify-otp", json={"phone": "+919999900001", "otp": "000000"})
    assert r.status_code == 401


def test_otp_single_use(client):
    otp = client.post("/auth/request-otp", json={"phone": "+919999900001"}).json()["dev_otp"]
    assert client.post("/auth/verify-otp", json={"phone": "+919999900001", "otp": otp}).status_code == 200
    assert client.post("/auth/verify-otp", json={"phone": "+919999900001", "otp": otp}).status_code == 401


def test_otp_request_rate_limited(client):
    codes = [client.post("/auth/request-otp", json={"phone": "+919999900001"}).status_code for _ in range(4)]
    assert codes[-1] == 429


def test_tampered_and_garbage_tokens_rejected(client):
    h = login(client)
    tok = h["Authorization"].split()[1]
    forged = jwt.encode({"sub": "U1002", "exp": 9999999999}, "wrong-secret", algorithm="HS256")
    for bad in (forged, tok[:-3] + "abc", "garbage"):
        r = client.post("/chat", json={"message": "balance"}, headers={"Authorization": f"Bearer {bad}"})
        assert r.status_code == 401


def test_balance_requires_login(client):
    out = chat(client, "what is my balance")
    assert out["route"] == "need_auth" and "45,210" not in out["reply"]
