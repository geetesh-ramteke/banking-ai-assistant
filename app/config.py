from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"
    database_url: str = "sqlite:///./bank.db"

    # auth
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_ttl_minutes: int = 15
    otp_ttl_seconds: int = 300
    otp_max_attempts: int = 5
    otp_max_requests_per_10min: int = 3
    expose_otp_in_dev: bool = True  # NEVER true in prod
    confirm_ttl_seconds: int = 120

    # LLM
    anthropic_api_key: str = ""
    llm_model: str = "claude-haiku-5-5"
    llm_timeout_s: float = 10.0

    # RAG
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "bank_policies"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunks_path: str = "data/index/chunks.jsonl"
    retrieve_k: int = 20
    rerank_top_n: int = 5
    rerank_min_score: float = 0.15  # sigmoid(score); below => abstain. Tune with scripts/eval_rag.py

    # NLU
    intent_model_path: str = "models/intent.joblib"
    intent_conf_threshold: float = 0.45
    negative_sentiment_threshold: float = -0.6


@lru_cache
def get_settings() -> Settings:
    return Settings()
