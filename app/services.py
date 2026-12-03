from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from app.config import Settings


@dataclass
class Services:
    settings: Settings
    session: Callable[[], Any]   # SQLAlchemy session factory
    classifier: Any              # .predict(text) -> IntentResult
    retriever: Any               # .search(query) -> (hits, abstain)
    llm: Any                     # .available / .complete()
    masker: Any                  # .mask(text)
    sentiment: Any               # .score(text)
    graph: Any = None


def build_services(settings: Settings) -> Services:
    from app.agent.graph import build_graph
    from app.db import make_session_factory
    from app.llm import LLM
    from app.nlu.intent import IntentClassifier
    from app.nlu.sentiment import Sentiment
    from app.rag.retriever import HybridRetriever
    from app.security.pii import PIIMasker
    from app.seed import seed

    sf = make_session_factory(settings.database_url)
    if settings.env == "dev":
        seed(sf)
    svc = Services(settings=settings, session=sf, classifier=IntentClassifier(settings.intent_model_path),
                   retriever=HybridRetriever(settings), llm=LLM(settings), masker=PIIMasker(),
                   sentiment=Sentiment())
    svc.graph = build_graph(svc)
    return svc
