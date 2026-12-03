"""Hybrid retrieval: dense (Qdrant) + BM25, fused with Reciprocal Rank Fusion, then cross-encoder rerank.
Abstains when the best reranked score is below a threshold."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from app.config import Settings

_tok = re.compile(r"\w+")


@dataclass
class Hit:
    id: str
    doc: str
    page: int
    text: str
    score: float


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def rrf(rank_lists: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranks in rank_lists:
        for r, _id in enumerate(ranks):
            scores[_id] = scores.get(_id, 0.0) + 1.0 / (k + r + 1)
    return sorted(scores, key=scores.get, reverse=True)


class HybridRetriever:
    def __init__(self, settings: Settings):
        from qdrant_client import QdrantClient
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.s = settings
        self.client = QdrantClient(url=settings.qdrant_url)
        self.embedder = SentenceTransformer(settings.embed_model)
        self.reranker = CrossEncoder(settings.rerank_model)
        with open(settings.chunks_path, encoding="utf-8") as f:
            self.chunks = {c["id"]: c for c in map(json.loads, f)}
        self.ids = list(self.chunks)
        self.bm25 = BM25Okapi([_tok.findall(self.chunks[i]["text"].lower()) for i in self.ids])

    def search(self, query: str) -> tuple[list[Hit], bool]:
        """Returns (hits, abstain)."""
        qv = self.embedder.encode([query], normalize_embeddings=True)[0].tolist()
        dense = self.client.query_points(self.s.qdrant_collection, query=qv, limit=self.s.retrieve_k).points
        dense_ids = [str(p.id) for p in dense]
        bm = self.bm25.get_scores(_tok.findall(query.lower()))
        bm_ids = [self.ids[i] for i in sorted(range(len(bm)), key=lambda i: bm[i], reverse=True)[: self.s.retrieve_k]
                  if bm[i] > 0]
        fused = rrf([dense_ids, bm_ids])[: self.s.retrieve_k]
        if not fused:
            return [], True
        pairs = [(query, self.chunks[i]["text"]) for i in fused]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(fused, scores), key=lambda x: x[1], reverse=True)[: self.s.rerank_top_n]
        hits = [Hit(i, self.chunks[i]["doc"], self.chunks[i]["page"], self.chunks[i]["text"], _sigmoid(float(sc)))
                for i, sc in ranked]
        abstain = hits[0].score < self.s.rerank_min_score
        return hits, abstain
