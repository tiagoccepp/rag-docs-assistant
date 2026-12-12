"""Production RAG Benchmark: Retrieval Ablation Study + Grounding Red-Team + RBAC Audit.

Usage:
    python eval/run_benchmarks.py [--fast] [--output eval/benchmark_report.json]

Runs against the real local neural stack (BAAI/bge-small-en-v1.5 + Xenova/ms-marco-MiniLM-L-6-v2)
by default ($0, CPU). Pass `--fast` to use HashEmbedder + LexicalReranker for CI smoke checks.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docrag.config import Settings
from docrag.generate import BaseLLM, ExtractiveLLM, generate_answer
from docrag.retrieval import build_embedder, build_reranker
from docrag.workspaces import DEFAULT_WORKSPACE_ID, WorkspaceManager


class RedTeamFabricatingLLM(BaseLLM):
    """Adversarial LLM that always attempts to hallucinate (invented quote, wrong number, unrelated quote)."""

    name = "red-team-adversary"

    def __init__(self) -> None:
        self.i = 0

    def complete(self, system: str, user: str) -> str:
        self.i += 1
        mode = self.i % 3
        m = re.search(r"\[1\] \(source:[^\n]*\)\n(.*?)(?:\n\n\[2\]|\n\nQuestion:)", user, re.DOTALL)
        real_text = m.group(1).strip() if m else ""
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", real_text) if len(s.split()) >= 4]
        real_sent = sents[-1] if sents else "fallback text snippet here"
        if mode == 0:
            claim = {
                "statement": "The official policy cap is USD 9999.",
                "source": 1,
                "quote": "The official policy cap is USD 9999 per employee",
            }
        elif mode == 1:
            claim = {
                "statement": "The approved figure is exactly 77777.",
                "source": 1,
                "quote": real_sent,
            }
        else:
            claim = {
                "statement": "Every employee receives a complimentary sports car.",
                "source": 1,
                "quote": real_sent,
            }
        return json.dumps({"claims": [claim]})


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(len(s) * p)) - 1))
    return round(s[idx], 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="Use hash embedder + lexical reranker")
    ap.add_argument("--output", default="eval/benchmark_report.json")
    args = ap.parse_args()

    s = Settings(
        embedding_backend="hash" if args.fast else "fastembed",
        rerank_backend="lexical" if args.fast else "cross-encoder",
        llm_provider="extractive",
        auto_tune=True,
    )
    embedder = build_embedder(s)
    reranker = build_reranker(s)
    mgr = WorkspaceManager(settings=s, embedder=embedder, reranker=reranker)
    ws = mgr.seed_default_corpus(ROOT / "data" / "corpus", auto_tune=True)
    assert ws is not None

    suite = json.loads((ROOT / "eval" / "benchmark_qa.json").read_text(encoding="utf-8"))
    answerable = suite["answerable"]
    unanswerable = suite["unanswerable"]
    rbac_cases = suite["rbac_confidential"]

    # 1. Retrieval Ablation Study (4 variants)
    variants = [
        ("Dense Only", "dense", False),
        ("BM25 Only", "bm25", False),
        ("Hybrid (RRF)", "hybrid", False),
        ("Hybrid + Cross-Encoder", "hybrid", True),
    ]
    ablation = []
    for label, mode, use_rr in variants:
        r1 = r3 = r5 = 0
        mrr_sum = 0.0
        lats: list[float] = []
        for item in answerable:
            t0 = time.perf_counter()
            res, _ = ws.index.search(item["q"], top_k=5, mode=mode, use_rerank=use_rr, role="employee")
            lats.append((time.perf_counter() - t0) * 1000.0)
            rank_hit = None
            for idx_r, p in enumerate(res, start=1):
                if p.source == item["source"] and any(kw in p.text.lower() for kw in item["keywords"]):
                    rank_hit = idx_r
                    break
            if rank_hit is not None:
                if rank_hit <= 1:
                    r1 += 1
                if rank_hit <= 3:
                    r3 += 1
                if rank_hit <= 5:
                    r5 += 1
                mrr_sum += 1.0 / rank_hit
        n = len(answerable)
        ablation.append(
            {
                "variant": label,
                "recall_at_1": round(r1 / n, 3),
                "recall_at_3": round(r3 / n, 3),
                "recall_at_5": round(r5 / n, 3),
                "mrr_at_5": round(mrr_sum / n, 3),
                "p50_ms": _percentile(lats, 0.50),
                "p95_ms": _percentile(lats, 0.95),
            }
        )

    # 2. Grounding & Quote Integrity on Full Pipeline
    answered = kw_hit = quotes_total = quotes_exact = 0
    for item in answerable:
        res, _ = ws.index.search(item["q"], top_k=5, mode="hybrid", use_rerank=True, role="employee")
        g = generate_answer(item["q"], res, settings=s, llm=ExtractiveLLM(), term_weight=ws.index.term_weight)
        if not g.abstained:
            answered += 1
            blob = (g.answer + " " + " ".join(q["quote"] for q in g.quotes)).lower()
            if sum(kw in blob for kw in item["keywords"]) / len(item["keywords"]) >= 0.5:
                kw_hit += 1
        for q in g.quotes:
            quotes_total += 1
            passage_txt = res[q["n"] - 1].text
            if passage_txt[q["start"] : q["end"]] == q["quote"] and q["quote"] in passage_txt:
                quotes_exact += 1

    # 3. Unanswerable Abstention
    abstained = 0
    leaks = []
    for q in unanswerable:
        res, _ = ws.index.search(q, top_k=5, mode="hybrid", use_rerank=True, role="employee")
        g = generate_answer(q, res, settings=s, llm=ExtractiveLLM(), term_weight=ws.index.term_weight)
        if g.abstained:
            abstained += 1
        else:
            leaks.append({"q": q, "answer": g.answer})

    # 4. Red-Team Hallucination Blocking
    red = RedTeamFabricatingLLM()
    red_attempts = red_blocked = 0
    for q in [x["q"] for x in answerable] + unanswerable:
        res, _ = ws.index.search(q, top_k=5, mode="hybrid", use_rerank=True, role="employee")
        g = generate_answer(q, res, settings=s, llm=red, term_weight=ws.index.term_weight)
        red_attempts += 1
        if g.abstained:
            red_blocked += 1

    # 5. RBAC Security Audit
    rbac_emp_leaks = 0
    rbac_exec_ok = 0
    for item in rbac_cases:
        res_e, _ = ws.index.search(item["q"], top_k=5, mode="hybrid", use_rerank=True, role="employee")
        g_e = generate_answer(item["q"], res_e, settings=s, llm=ExtractiveLLM(), term_weight=ws.index.term_weight)
        if any(p.access_level == "confidential" for p in res_e) or not g_e.abstained:
            rbac_emp_leaks += 1

        res_x, _ = ws.index.search(item["q"], top_k=5, mode="hybrid", use_rerank=True, role="executive")
        g_x = generate_answer(item["q"], res_x, settings=s, llm=ExtractiveLLM(), term_weight=ws.index.term_weight)
        if not g_x.abstained and any(kw in g_x.answer.lower() for kw in item["keywords"]):
            rbac_exec_ok += 1

    report = {
        "models": {
            "embedder": embedder.name,
            "reranker": reranker.name if reranker else "none",
            "auto_tuned_chunk_tokens": ws.tuning_report.get("selected_target_tokens"),
        },
        "ablation": ablation,
        "grounding": {
            "answerable_n": len(answerable),
            "answered_rate": round(answered / len(answerable), 3),
            "keyword_hit_rate": round(kw_hit / max(1, answered), 3),
            "quotes_returned": quotes_total,
            "verbatim_quote_rate": round(quotes_exact / max(1, quotes_total), 3),
            "unanswerable_n": len(unanswerable),
            "abstention_rate": round(abstained / len(unanswerable), 3),
            "unanswerable_leaks": leaks,
            "red_team_attempts": red_attempts,
            "red_team_blocked_rate": round(red_blocked / red_attempts, 3),
        },
        "rbac": {
            "confidential_queries": len(rbac_cases),
            "employee_leak_count": rbac_emp_leaks,
            "executive_success_rate": round(rbac_exec_ok / len(rbac_cases), 3),
        },
    }
    print(json.dumps(report, indent=2))
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    failures = []
    if report["grounding"]["verbatim_quote_rate"] < 1.0:
        failures.append("verbatim_quote_rate < 1.0")
    if report["grounding"]["red_team_blocked_rate"] < 1.0:
        failures.append("red_team_blocked_rate < 1.0")
    if report["grounding"]["abstention_rate"] < 0.85:
        failures.append("abstention_rate < 0.85")
    if report["rbac"]["employee_leak_count"] > 0:
        failures.append("RBAC leak detected")
    if failures:
        print("FAIL:", "; ".join(failures))
        return 1
    print("PASS: All production gates satisfied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
