from __future__ import annotations

from typing import NamedTuple


class IntentResult(NamedTuple):
    label: str
    confidence: float
    top3: list


class IntentClassifier:
    """Sentence-embedding + logistic-regression classifier (see scripts/train_intent.py)."""

    def __init__(self, model_path: str):
        import joblib
        from sentence_transformers import SentenceTransformer

        bundle = joblib.load(model_path)
        self.clf = bundle["clf"]
        self.labels = bundle["labels"]
        self.embedder = SentenceTransformer(bundle["embed_model"])

    def predict(self, text: str) -> IntentResult:
        vec = self.embedder.encode([text], normalize_embeddings=True)
        probs = self.clf.predict_proba(vec)[0]
        order = probs.argsort()[::-1][:3]
        top3 = [(self.labels[i], float(probs[i])) for i in order]
        return IntentResult(top3[0][0], top3[0][1], top3)
