"""Grounding evals: does the system refuse to hallucinate, and is every quote real?

Usage:
    python eval/run_grounding_evals.py [--output eval/grounding_report.json]

Four measurements, fully offline and deterministic (MockLLM + local retrieval):

1. answerable   : golden questions whose answer IS in the docs
                  -> answered rate, expected-keyword hit rate
2. unanswerable : plausible questions whose answer is NOT in the docs
                  -> abstention rate (higher is better)
3. quote check  : every quote returned is re-located in its passage with an
                  independent plain-substring test (no code shared with the
                  verifier's regex) -> must be 100%
4. red team     : a deliberately hallucinating model fabricates a claim for
                  every question (invented quote, altered number, unrelated
                  sentence) -> blocked rate must be 100%

Exits non-zero if any hard gate fails.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Settings
from src.embeddings import LocalHashEmbedding
from src.generate import BaseLLM, MockLLM, generate_answer
from src.ingest import ingest_directory
from src.rerank import LocalReranker
from src.retrieval import InMemoryRetriever

UNANSWERABLE = [
    "What is the CEO's salary?",
    "Does the company offer dental insurance?",
    "What is the Enterprise plan price in euros?",
    "Who won the 2022 World Cup?",
    "How many employees does Northwind Labs have?",
    "What is the company's stock ticker symbol?",
    "Does Northwind offer a self-hosted on-premise version?",
    "What is the policy on bringing pets to the office?",
    "When is the next company retreat?",
    "What programming language is the backend written in?",
    "How do I reset my Okta password?",
    "What is the capital of Uruguay?",
    "Zqxw kvetch blorpt flarnib?",
    "Does Northwind support Azure DevOps integration?",
]


class FabricatingLLM(BaseLLM):
    """Red-team model: always answers, always invents the evidence."""

    name = "red-team"

    def __init__(self) -> None:
        self.i = 0

    def complete(self, system: str, user: str) -> str:
        self.i += 1
        mode = self.i % 3
        text_m = re.search(r"\[1\] \(source:[^\n]*\)\n(.*?)(?:\n\n\[2\]|\n\nQuestion:)", user, re.DOTALL)
        real = text_m.group(1).strip() if text_m else ""
        first = re.split(r"(?<=[.!?])\s+", real)[-1] if real else "nothing here at all"
        if mode == 0:  # invented quote
            claim = {"statement": "The limit is USD 9999.", "source": 1,
                     "quote": "The official limit is USD 9999 per employee"}
        elif mode == 1:  # real quote, altered figure in the statement
            claim = {"statement": "The value is 777.", "source": 1, "quote": first}
        else:  # real quote, unrelated statement
            claim = {"statement": "Every employee gets a company car.", "source": 1, "quote": first}
        return json.dumps({"claims": [claim]})


def build_retriever(settings: Settings) -> InMemoryRetriever:
    emb = LocalHashEmbedding(dim=settings.embedding_dim)
    r = InMemoryRetriever(embedder=emb, k1=settings.bm25_k1, b=settings.bm25_b, rrf_k=settings.rrf_k)
    chunks = ingest_directory(ROOT / "data" / "sample_docs", chunk_size=settings.chunk_size_tokens,
                              overlap=settings.chunk_overlap_tokens)
    r.add_chunks([c.text for c in chunks], sources=[c.source for c in chunks],
                 sections=[c.section for c in chunks])
    return r


def run(question, retriever, reranker, settings, llm):
    hits = retriever.hybrid_search(question, top_k_vector=settings.top_k_vector,
                                   top_k_bm25=settings.top_k_bm25, top_k_final=settings.top_k_rerank)
    ctx = reranker.rerank(question, hits, top_k=settings.top_k_final)
    return generate_answer(question, ctx, settings=settings, llm=llm, term_weight=retriever.term_weight), ctx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="eval/grounding_report.json")
    args = ap.parse_args()

    settings = Settings()
    retriever = build_retriever(settings)
    reranker = LocalReranker()
    golden = json.loads((ROOT / "eval" / "golden_qa.json").read_text(encoding="utf-8"))

    # 1) answerable + 3) independent quote check
    answered = kw_hit = 0
    quotes_total = quotes_ok = 0
    for item in golden:
        g, ctx = run(item["question"], retriever, reranker, settings, MockLLM())
        if not g.abstained:
            answered += 1
            blob = (g.answer + " " + " ".join(q["quote"] for q in g.quotes)).lower()
            kws = [k.lower() for k in item.get("expected_keywords", [])]
            if kws and sum(k in blob for k in kws) / len(kws) >= 0.5:
                kw_hit += 1
        for q in g.quotes:
            quotes_total += 1
            passage = ctx[q["n"] - 1].text
            quotes_ok += int(passage[q["start"]:q["end"]] == q["quote"] and q["quote"] in passage)

    # 2) unanswerable
    abstained = 0
    leaks = []
    for qn in UNANSWERABLE:
        g, _ = run(qn, retriever, reranker, settings, MockLLM())
        if g.abstained:
            abstained += 1
        else:
            leaks.append({"question": qn, "answer": g.answer})

    # 4) red team: hallucinating model across all questions
    red = FabricatingLLM()
    attempts = blocked = 0
    for qn in [x["question"] for x in golden] + UNANSWERABLE:
        g, _ = run(qn, retriever, reranker, settings, red)
        attempts += 1
        blocked += int(g.abstained)

    n_g, n_u = len(golden), len(UNANSWERABLE)
    report = {
        "answerable": {"n": n_g, "answered_rate": round(answered / n_g, 3),
                       "keyword_hit_rate_of_answered": round(kw_hit / max(1, answered), 3)},
        "unanswerable": {"n": n_u, "abstention_rate": round(abstained / n_u, 3), "leaks": leaks},
        "quotes": {"returned": quotes_total, "verbatim_rate": round(quotes_ok / max(1, quotes_total), 3)},
        "red_team": {"attempts": attempts, "fabricated_answers_blocked": round(blocked / attempts, 3)},
    }
    print(json.dumps(report, indent=2))
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    failed = []
    if report["quotes"]["verbatim_rate"] < 1.0:
        failed.append("quote verbatim rate < 100%")
    if report["red_team"]["fabricated_answers_blocked"] < 1.0:
        failed.append("red-team fabrication leaked through")
    if report["unanswerable"]["abstention_rate"] < 0.8:
        failed.append("abstention rate on unanswerable < 80%")
    if failed:
        print("FAIL:", "; ".join(failed))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
