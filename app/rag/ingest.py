"""Ingest policy docs (PDF / .md / .txt) into Qdrant + a BM25 chunk store, keeping page numbers.
Markdown/text files mark pages with a line:  <!-- page: N -->

Run: python -m app.rag.ingest [--dir data/policies]"""
from __future__ import annotations

import argparse
import json
import re
import uuid
from pathlib import Path

from app.config import get_settings

PAGE_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->")


def load_pages(path: Path) -> list[tuple[int, str]]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(PdfReader(str(path)).pages)]
    text = path.read_text(encoding="utf-8")
    parts = PAGE_RE.split(text)  # ['', '1', text1, '2', text2...]
    if len(parts) == 1:
        return [(1, text)]
    return [(int(parts[i]), parts[i + 1]) for i in range(1, len(parts), 2)]


def chunk_text(text: str, max_words: int = 140, overlap: int = 25) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], []
    for p in paras:
        words = p.split()
        if cur and len(cur) + len(words) > max_words:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:]
        cur.extend(words)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def build_chunks(doc_dir: Path) -> list[dict]:
    out = []
    for path in sorted(doc_dir.glob("*")):
        if path.suffix.lower() not in {".pdf", ".md", ".txt"}:
            continue
        for page, text in load_pages(path):
            for i, c in enumerate(chunk_text(text)):
                out.append({"id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path.name}:{page}:{i}")),
                            "doc": path.name, "page": page, "text": c})
    return out


def main() -> None:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from sentence_transformers import SentenceTransformer

    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/policies")
    args = ap.parse_args()
    s = get_settings()

    chunks = build_chunks(Path(args.dir))
    if not chunks:
        raise SystemExit(f"No documents found in {args.dir}")
    Path(s.chunks_path).parent.mkdir(parents=True, exist_ok=True)
    with open(s.chunks_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")

    model = SentenceTransformer(s.embed_model)
    vecs = model.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True)
    client = QdrantClient(url=s.qdrant_url)
    client.recreate_collection(s.qdrant_collection,
                               vectors_config=VectorParams(size=vecs.shape[1], distance=Distance.COSINE))
    client.upsert(s.qdrant_collection, points=[
        PointStruct(id=c["id"], vector=v.tolist(), payload={k: c[k] for k in ("doc", "page", "text")})
        for c, v in zip(chunks, vecs)])
    print(f"Ingested {len(chunks)} chunks from {args.dir}")


if __name__ == "__main__":
    main()
