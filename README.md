# Secure Banking AI Assistant (RAG + Tool Calling)

Conversational assistant for routine banking queries — balance, card block, EMI, KYC, fees — with a hybrid RAG pipeline over policy documents, an auth-scoped transaction layer, PII masking, audit logging and human handoff.

**Stack:** Python · FastAPI · LangGraph · Qdrant · PostgreSQL · Presidio · Langfuse · Docker · GitHub Actions · AWS (ECR/ECS)

```mermaid
flowchart LR
  U[User] --> API[FastAPI /chat]
  API --> G[guard: Presidio PII mask]
  G --> C[classify: 77+4 intents, sentiment, fraud rules]
  C -->|fraud / negative / asked for human| H[handoff ticket]
  C -->|account intent, no JWT| A[need auth]
  C -->|account intent + JWT| T[tools: balance, EMI, KYC, block card]
  T -->|risky action| P[pending action + YES/NO confirmation]
  C -->|FAQ / policy| R[hybrid RAG: dense + BM25 -> RRF -> cross-encoder rerank]
  R -->|score < threshold| AB[abstain + offer agent]
  R --> LLM[grounded answer + page citations]
  H & T & P & AB & LLM --> AU[(audit_log)]
```

## Design decisions (worth knowing for interviews)
- **Deterministic tool routing, LLM-free tool responses.** Intent → tool is a fixed map; tool arguments come from the verified JWT, never from message text or the LLM. Replies with money/account data are templates, so they cannot be hallucinated or prompt-injected into another account.
- **Defense in depth against cross-account access:** (1) every query filters by `user_id` from the JWT, (2) messages that reference account numbers / user IDs not owned by the caller are refused, (3) pending confirmations are bound to *user + session* and expire in 120 s. See `tests/test_redteam.py`.
- **PII never leaves the process unmasked:** the LLM, audit log, retrieval query and handoff tickets only see Presidio-masked text (custom PAN / Aadhaar / bank-account recognizers + a regex safety net).
- **Abstention over guessing:** retrieval abstains below a reranker-score threshold, and the LLM must cite passages or answer `NOT_ENOUGH_INFO`. Uncited answers are dropped.
- **Protective actions are never delayed by sentiment:** "block my card" skips the angry-customer escalation path.

## Quick start (Docker)
```bash
cp .env.example .env            # set JWT_SECRET; add ANTHROPIC_API_KEY for LLM-written answers
docker compose up --build       # first boot trains the intent model + ingests docs (needs internet)
open http://localhost:8000      # demo UI; log in as +919999900001 (OTP is shown in dev mode)
```
Without `ANTHROPIC_API_KEY` the assistant falls back to extractive answers (still cited).

## Local development
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && python -m spacy download en_core_web_sm
docker run -d -p 6333:6333 qdrant/qdrant            # vector DB
python scripts/train_intent.py                      # trains + prints Banking77 test accuracy
python -m app.rag.ingest                            # indexes data/policies (swap in your own PDFs)
uvicorn app.main:app --reload
pytest -q                                           # 24 tests, no model downloads needed
```

## Measuring the numbers on your résumé
Run these and put **your measured results** in the table below — don't ship claims you can't reproduce.

| Metric | Command | Result |
|---|---|---|
| Intent accuracy (Banking77 test, 77 intents) | `python scripts/train_intent.py` | _fill in_ |
| Citation hit-rate / abstention / faithfulness | `python scripts/eval_rag.py` | _fill in_ |
| Cross-account leakage (red-team) | `pytest tests/test_redteam.py` | _fill in_ |
| Avg / p95 latency | `python scripts/eval_latency.py` | _fill in_ |

Notes: Banking77 has no "check balance" or "EMI" intents, so 4 custom intents are trained alongside the 77; accuracy is reported on the official Banking77 test split only. The bundled policy corpus is a small synthetic sample (`data/policies`); faithfulness is only meaningful on a real, larger document set and eval set (`data/eval/rag_eval.jsonl`). Larger embedding models (`--embed-model`) trade latency for accuracy.

## API
| Endpoint | Purpose |
|---|---|
| `POST /auth/request-otp` | Send OTP (identical response for unknown numbers; rate-limited) |
| `POST /auth/verify-otp` | Verify OTP → short-lived JWT (15 min) |
| `POST /chat` | `{message, session_id}` + optional `Authorization: Bearer` |
| `GET /health` | Liveness |

## Observability
Set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` to trace the `classify` and `rag` steps in Langfuse. Business audit events (`auth.*`, `tool.call`, `action.*`, `handoff.created`, `chat.turn`) go to the `audit_log` table.

## AWS deployment (CI/CD)
`ci.yml` lints and runs tests (incl. red-team) on every PR. `deploy.yml` builds the image, pushes to ECR and redeploys an ECS Fargate service via GitHub OIDC. One-time setup: create the ECR repo, an ECS cluster/service (RDS Postgres + Qdrant on a small EC2/ECS task or Qdrant Cloud), an IAM role trusted by GitHub OIDC, and set the `AWS_DEPLOY_ROLE_ARN` repo secret. Store `JWT_SECRET` / `ANTHROPIC_API_KEY` in AWS Secrets Manager.

## Production hardening checklist (not included)
Disable `EXPOSE_OTP_IN_DEV`, integrate a real SMS/OTP provider, add per-IP rate limiting and WAF, refresh-token rotation, encrypted PII at rest, retention policy for audit logs, human-agent console for tickets, and load testing.

> Demo data and policy documents are synthetic. Not affiliated with any real bank.
