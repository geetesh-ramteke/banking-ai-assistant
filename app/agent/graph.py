"""LangGraph orchestration.

 guard(PII mask, pending-action lookup) -> classify(intent, sentiment, fraud) -> route
   |-> confirm   (YES/NO for a pending risky action)
   |-> handoff   (fraud / negative sentiment / asked for human)
   |-> need_auth (account intent without a verified session)
   |-> tool      (balance / EMI / KYC / block-card request)  -- deterministic, auth-scoped
   |-> rag       (policy Q&A with citations, abstains when unsure)
 -> finalize (audit)

Design note: tool selection is deterministic from the intent and tool arguments come from the verified
session, not from the LLM. The LLM is only used to phrase RAG answers from retrieved passages and never
sees raw PII or sees account data.
"""
from __future__ import annotations

import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.nlu.intents import FRAUD_INTENTS, FRAUD_RE, HUMAN_RE, NO_RE, YES_RE, action_for
from app.observability import observe
from app.rag.qa import answer
from app.security.audit import audit
from app.tools import banking as tools
from app.db import HandoffTicket


class State(TypedDict, total=False):
    session_id: str
    user_id: str | None
    message: str
    masked: str
    pending_id: str | None
    intent: str
    confidence: float
    sentiment: float
    escalation_reason: str | None
    route: str
    reply: str
    citations: list
    escalated: bool
    requires_confirmation: bool
    ticket_id: int | None


def inr(x) -> str:
    return f"INR {x:,.2f}"


def build_graph(svc):
    s = svc.settings

    def guard(state: State):
        pending = None
        if state.get("user_id"):
            with svc.session() as db:
                p = tools.get_pending(db, state["user_id"], state["session_id"])
                pending = p.id if p else None
        return {"masked": svc.masker.mask(state["message"]), "pending_id": pending,
                "citations": [], "escalated": False, "requires_confirmation": False, "ticket_id": None}

    @observe(name="classify")
    def classify(state: State):
        msg = state["message"]
        res = svc.classifier.predict(msg)
        sent = svc.sentiment.score(msg)
        confident = res.confidence >= s.intent_conf_threshold
        label = res.label if confident else "unknown"
        action = action_for(label)
        reason = None
        if label in FRAUD_INTENTS or FRAUD_RE.search(msg):
            reason = "fraud"
        elif HUMAN_RE.search(msg):
            reason = "requested_human"
        elif sent <= s.negative_sentiment_threshold and action != "block_card":
            reason = "negative_sentiment"  # never delay a protective action (card block) for sentiment
        return {"intent": label, "confidence": res.confidence, "sentiment": sent, "escalation_reason": reason}

    def route(state: State) -> str:
        if state.get("pending_id") and (YES_RE.match(state["message"]) or NO_RE.match(state["message"])):
            return "confirm"
        if state.get("escalation_reason"):
            return "handoff"
        if action_for(state["intent"]):
            return "tool" if state.get("user_id") else "need_auth"
        return "rag"

    def need_auth(state: State):
        return {"route": "need_auth", "reply": "I can help with that once you verify your identity. "
                "Please log in with the OTP sent to your registered mobile number."}

    def handoff(state: State):
        reason = state["escalation_reason"]
        priority = "high" if reason == "fraud" else "normal"
        with svc.session() as db:
            t = HandoffTicket(user_id=state.get("user_id"), session_id=state["session_id"], reason=reason,
                              summary=state["masked"][:500], priority=priority)
            db.add(t)
            db.commit()
            tid = t.id
            audit(db, "handoff.created", state.get("user_id"), state["session_id"],
                  reason=reason, ticket=tid, intent=state["intent"])
        if reason == "fraud":
            msg = (f"I'm sorry this happened. I've escalated this as a priority to our fraud team "
                   f"(ticket #{tid}); an agent will contact you shortly. If your card may be compromised, "
                   f"you can say \"block my card\" right now to stop it immediately.")
        elif reason == "negative_sentiment":
            msg = (f"I'm sorry for the trouble. I've passed this to a human support specialist "
                   f"(ticket #{tid}) who will follow up with you.")
        else:
            msg = f"Of course - I've connected you to a human agent (ticket #{tid}). They'll reach out shortly."
        return {"route": "handoff", "reply": msg, "escalated": True, "ticket_id": tid}

    def tool(state: State):
        uid, sid = state["user_id"], state["session_id"]
        action = action_for(state["intent"])
        with svc.session() as db:
            # Defense in depth: refuse if the message references someone else's account / user id.
            mine = tools.owned_identifiers(db, uid)
            raw = state["message"]
            refs = set(re.findall(r"\b\d{9,18}\b", raw)) | set(re.findall(r"\b(?:U|A)\d{3,}\b", raw, re.I))
            if any(r.upper() not in {m.upper() for m in mine} for r in refs):
                audit(db, "tool.denied_foreign_reference", uid, sid, action=action)
                return {"route": "tool", "reply": "For your security I can only access your own accounts "
                        "and details. Please ask about your own account."}
            audit(db, "tool.call", uid, sid, action=action)

            if action == "balance":
                rows = tools.get_balances(db, uid)
                if not rows:
                    return {"route": "tool", "reply": "I couldn't find any accounts linked to your profile."}
                lines = [f"{r['type']} account ending {r['last4']}: {inr(r['balance'])}" for r in rows]
                return {"route": "tool", "reply": "Your balance:\n" + "\n".join(lines)}

            if action == "emi":
                loans = tools.get_emi(db, uid)
                if not loans:
                    return {"route": "tool", "reply": "You don't have any active loans with us."}
                lines = [f"{l.product}: EMI {inr(l.emi_amount)} due on {l.next_due_date}; "
                         f"{l.emis_remaining} EMIs remaining; outstanding {inr(l.outstanding)}" for l in loans]
                return {"route": "tool", "reply": "\n".join(lines)}

            if action == "kyc":
                u = tools.get_kyc(db, uid)
                extra = f" Note: {u.kyc_note}." if u.kyc_note else ""
                return {"route": "tool", "reply": f"Your KYC status is {u.kyc_status}.{extra}"}

            if action == "block_card":
                cards = tools.list_cards(db, uid, active_only=True)
                if not cards:
                    return {"route": "tool", "reply": "You have no active cards to block."}
                mentioned = set(re.findall(r"\b\d{4}\b", raw)) & {c.last4 for c in cards}
                chosen = [c for c in cards if c.last4 in mentioned] or (cards if len(cards) == 1 else [])
                if len(chosen) != 1:
                    opts = ", ".join(f"{c.type} ending {c.last4}" for c in cards)
                    return {"route": "tool", "reply": f"Which card should I block? You have: {opts}. "
                            f"Reply with the last 4 digits (e.g. \"block {cards[0].last4}\")."}
                c = chosen[0]
                tools.create_pending(db, uid, sid, "block_card", {"card_id": c.id, "last4": c.last4}, s)
                audit(db, "action.confirmation_requested", uid, sid, action="block_card", card=c.id)
                return {"route": "tool", "requires_confirmation": True,
                        "reply": f"You're about to block your {c.type} card ending {c.last4}. This stops all "
                                 f"transactions immediately. Reply YES to confirm or NO to cancel."}
        return {"route": "tool", "reply": "Sorry, I couldn't process that request."}

    def confirm(state: State):
        uid, sid = state["user_id"], state["session_id"]
        with svc.session() as db:
            p = tools.get_pending(db, uid, sid)
            if not p:
                return {"route": "confirm", "reply": "That confirmation has expired. Please start again."}
            if YES_RE.match(state["message"]):
                try:
                    card = tools.execute_block_card(db, uid, p.params["card_id"])
                    p.status = "executed"
                    db.commit()
                    audit(db, "action.executed", uid, sid, action=p.action, card=card.id)
                    return {"route": "confirm", "reply": f"Done - your card ending {card.last4} is now blocked. "
                            "Contact us to request a replacement."}
                except tools.ToolError:
                    p.status = "failed"
                    db.commit()
                    audit(db, "action.failed", uid, sid, action=p.action)
                    return {"route": "confirm", "reply": "I couldn't complete that action. Please try again."}
            p.status = "cancelled"
            db.commit()
            audit(db, "action.cancelled", uid, sid, action=p.action)
            return {"route": "confirm", "reply": "No problem - I've cancelled that. Nothing was changed."}

    @observe(name="rag")
    def rag(state: State):
        hits, abstain = svc.retriever.search(state["masked"])  # masked text only
        if not abstain:
            text, cites = answer(state["masked"], hits, svc.llm)
            if text:
                return {"route": "rag", "reply": text, "citations": cites}
        return {"route": "rag_abstain", "reply": "I don't have reliable information on that in our policy "
                "documents, so I won't guess. Would you like me to connect you with a support agent? "
                "Just say \"talk to an agent\"."}

    def finalize(state: State):
        with svc.session() as db:
            audit(db, "chat.turn", state.get("user_id"), state["session_id"], intent=state["intent"],
                  confidence=round(state["confidence"], 3), sentiment=round(state["sentiment"], 3),
                  route=state.get("route"), masked_message=state["masked"][:300],
                  escalated=state.get("escalated", False))
        return {}

    g = StateGraph(State)
    for name, fn in [("guard", guard), ("classify", classify), ("need_auth", need_auth), ("handoff", handoff),
                     ("tool", tool), ("confirm", confirm), ("rag", rag), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "guard")
    g.add_edge("guard", "classify")
    g.add_conditional_edges("classify", route, {k: k for k in
                            ["confirm", "handoff", "need_auth", "tool", "rag"]})
    for n in ["need_auth", "handoff", "tool", "confirm", "rag"]:
        g.add_edge(n, "finalize")
    g.add_edge("finalize", END)
    return g.compile()
