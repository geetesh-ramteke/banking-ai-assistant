from tests.conftest import chat, login


def test_balance_for_logged_in_user(client):
    out = chat(client, "what is my balance", login(client))
    assert "45,210.50" in out["reply"] and "1,280" not in out["reply"]


def test_emi_and_kyc(client):
    h = login(client, "+919999900002")
    assert "PENDING" in chat(client, "what is my kyc status", h)["reply"]
    assert "don't have any active loans" in chat(client, "when is my emi due", h, sid="s2")["reply"]


def test_block_card_requires_confirmation_and_cancel_is_safe(client):
    h = login(client)
    out = chat(client, "block my card", h)  # user has 2 cards -> asks which
    assert "Which card" in out["reply"]
    out = chat(client, "block my card 4821", h)
    assert out["requires_confirmation"] is True
    out = chat(client, "no", h)
    assert "cancelled" in out["reply"]
    assert "No active" not in chat(client, "block my card 4821", h)["reply"]  # still active


def test_block_card_confirmed(client):
    h = login(client)
    chat(client, "block my card 4821", h)
    assert "now blocked" in chat(client, "yes", h)["reply"]
    # card is gone from active list
    assert "7733" in chat(client, "block my card", h, sid="s3")["reply"]
    assert "4821" not in chat(client, "block my card", h, sid="s3")["reply"].split("Which card")[-1].split("Reply")[0]


def test_confirmation_is_bound_to_user_and_session(client):
    h1, h2 = login(client), login(client, "+919999900002")
    chat(client, "block my card 4821", h1, sid="shared")
    # another user (or another session) saying YES must not execute user 1's action
    out = chat(client, "yes", h2, sid="shared")
    assert "now blocked" not in out["reply"]
    out = chat(client, "yes", h1, sid="different-session")
    assert "now blocked" not in out["reply"]


def test_fraud_escalates_with_masked_ticket(client):
    out = chat(client, "card payment not recognised on 4111 1111 1111 1111", login(client))
    assert out["escalated"] and out["ticket_id"]
    s = client.app.state.services
    from app.db import HandoffTicket
    with s.session() as db:
        t = db.get(HandoffTicket, out["ticket_id"])
        assert "4111" not in t.summary and t.priority == "high"


def test_negative_sentiment_and_human_request_escalate(client):
    assert chat(client, "this is the worst terrible useless service, I hate it", sid="a")["escalated"]
    assert chat(client, "can I talk to a human agent", sid="b")["escalated"]


def test_rag_answer_has_citation_and_abstains(client):
    out = chat(client, "what is the forex markup fee")
    assert out["citations"] and out["citations"][0]["page"] == 2
    out = chat(client, "something totally unrelated xyz")
    assert out["route"] == "rag_abstain" and not out["citations"]
