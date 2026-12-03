"""Intent taxonomy: 77 Banking77 intents + 4 custom transactional intents."""
import re

CUSTOM_INTENTS = {"check_balance", "emi_due", "kyc_status", "block_card"}

# Intents that start the "block card" flow (needs auth + confirmation)
BLOCK_FLOW = {"block_card", "lost_or_stolen_card", "card_swallowed"}

# Potential fraud -> immediate human handoff
FRAUD_INTENTS = {
    "compromised_card", "card_payment_not_recognised", "direct_debit_payment_not_recognised",
    "cash_withdrawal_not_recognised", "lost_or_stolen_phone",
}

FRAUD_RE = re.compile(
    r"\b(fraud\w*|scam\w*|phish\w*|hack\w*|unauthori[sz]ed|didn'?t (make|authori[sz]e)|"
    r"not (me|mine)|someone (used|stole|has)|suspicious|identity theft)\b", re.I)
HUMAN_RE = re.compile(r"\b(human|real person|agent|representative|customer care|speak to someone)\b", re.I)
YES_RE = re.compile(r"^\s*(yes|y|yep|confirm|confirmed|ok|okay|proceed|go ahead|do it)\b", re.I)
NO_RE = re.compile(r"^\s*(no|n|nope|cancel|stop|don'?t|abort)\b", re.I)


def action_for(label: str) -> str | None:
    if label == "check_balance":
        return "balance"
    if label in BLOCK_FLOW:
        return "block_card"
    if label == "emi_due":
        return "emi"
    if label == "kyc_status":
        return "kyc"
    return None
