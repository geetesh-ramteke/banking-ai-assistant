"""Evaluate retrieval + grounded answers on data/eval/rag_eval.jsonl.

Metrics:
  citation_hit_rate   top-ranked citation points at the expected doc+page (answerable questions)
  abstention_rate     fraction of UNanswerable questions where the system abstains
  false_abstain_rate  fraction of answerable questions where it wrongly abstains
  faithfulness        LLM-as-judge: share of answers fully supported by the cited passages (needs ANTHROPIC_API_KEY)

Add your own questions to the JSONL; 14 samples is a smoke test, not a benchmark.
Run: python scripts/eval_rag.py"""
import json
from pathlib import Path

from app.config import get_settings
from app.llm import LLM
from app.rag.qa import answer
from app.rag.retriever import HybridRetriever

JUDGE = """You are a strict grader. Given CONTEXT passages and an ANSWER, reply with exactly one word:
SUPPORTED if every factual claim in the answer is stated in the context, otherwise UNSUPPORTED."""


def main():
    s = get_settings()
    retr, llm = HybridRetriever(s), LLM(s)
    rows = [json.loads(l) for l in Path("data/eval/rag_eval.jsonl").read_text().splitlines() if l.strip()]
    hit = abst_ok = false_abst = n_ans = n_unans = supported = judged = 0
    for r in rows:
        hits, abstain = retr.search(r["q"])
        text, cites = (None, []) if abstain else answer(r["q"], hits, llm)
        abstained = abstain or text is None
        if r["answerable"]:
            n_ans += 1
            if abstained:
                false_abst += 1
                continue
            if (cites[0]["doc"], cites[0]["page"]) == (r["doc"], r["page"]):
                hit += 1
            if llm.available:
                ctx = "\n".join(h.text for h in hits)
                verdict = llm.complete(JUDGE, f"CONTEXT:\n{ctx}\n\nANSWER:\n{text}", max_tokens=5)
                judged += 1
                supported += verdict.strip().upper().startswith("SUPPORTED")
        else:
            n_unans += 1
            abst_ok += abstained
    report = {
        "n_answerable": n_ans, "n_unanswerable": n_unans,
        "citation_hit_rate": hit / max(n_ans, 1),
        "false_abstain_rate": false_abst / max(n_ans, 1),
        "abstention_rate_on_unanswerable": abst_ok / max(n_unans, 1),
        "faithfulness": (supported / judged) if judged else None,
    }
    print(json.dumps(report, indent=2))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/rag_metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
