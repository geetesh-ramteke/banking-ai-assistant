#!/usr/bin/env sh
set -e
# Train intent model on first boot if not baked into the image (needs internet for Banking77 + HF models)
[ -f models/intent.joblib ] || python scripts/train_intent.py
# Ingest policy docs on first boot
[ -f data/index/chunks.jsonl ] || python -m app.rag.ingest
python -m app.seed
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
