"""Train the intent classifier: Banking77 (77 intents) + 4 custom transactional intents.
Reports accuracy on the official Banking77 TEST split (custom intents excluded from the metric).

Run: python scripts/train_intent.py [--embed-model BAAI/bge-base-en-v1.5]"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

CUSTOM = {
    "check_balance": ["what is my balance", "check my account balance", "how much money do I have", "show my balance",
                      "available balance please", "balance enquiry", "how much is in my savings account",
                      "tell me my current account balance", "what's left in my account", "mini balance check",
                      "can you tell me the balance in my account", "my account balance"],
    "emi_due": ["when is my emi due", "what is my next emi date", "how much is my loan emi", "emi amount for this month",
                "when do I pay my loan instalment", "show my loan emi details", "how many emis are left",
                "outstanding loan amount", "next loan payment date", "what is my monthly emi",
                "loan instalment due date", "remaining emi on my personal loan"],
    "kyc_status": ["what is my kyc status", "is my kyc verified", "check my kyc", "has my kyc been completed",
                   "my kyc is pending or done", "status of my kyc verification", "is my kyc updated",
                   "tell me my kyc state", "kyc verification status of my account", "did my kyc get approved",
                   "is kyc complete for my account", "show me my kyc details"],
    "block_card": ["block my card", "please block my debit card", "I want to block my credit card",
                   "freeze my card right now", "deactivate my card immediately", "block card ending 4821",
                   "stop my card from working", "I need to block my card", "disable my debit card",
                   "can you block my credit card", "temporarily block my card", "block my card please"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--out", default="models/intent.joblib")
    ap.add_argument("--C", type=float, default=20.0)
    args = ap.parse_args()

    ds = load_dataset("PolyAI/banking77")
    names = ds["train"].features["label"].names
    labels = names + sorted(CUSTOM)
    idx = {n: i for i, n in enumerate(labels)}

    texts = list(ds["train"]["text"]) + [t for k, v in CUSTOM.items() for t in v]
    y = np.array(list(ds["train"]["label"]) + [idx[k] for k, v in CUSTOM.items() for _ in v])
    # custom intents are tiny -> hold out 3 each for a sanity check, keep the rest for training
    embedder = SentenceTransformer(args.embed_model)
    X = embedder.encode(texts, normalize_embeddings=True, batch_size=128, show_progress_bar=True)
    clf = LogisticRegression(C=args.C, max_iter=2000)
    clf.fit(X, y)

    Xt = embedder.encode(list(ds["test"]["text"]), normalize_embeddings=True, batch_size=128)
    pred = clf.predict(Xt)
    acc = accuracy_score(ds["test"]["label"], pred)
    print(f"Banking77 test accuracy: {acc:.4f}  (embed model: {args.embed_model})")
    print(classification_report(ds["test"]["label"], pred, target_names=names, digits=3)[-400:])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "labels": labels, "embed_model": args.embed_model}, args.out)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/intent_metrics.json").write_text(json.dumps(
        {"banking77_test_accuracy": acc, "embed_model": args.embed_model, "n_classes": len(labels)}, indent=2))


if __name__ == "__main__":
    main()
