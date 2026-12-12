#!/usr/bin/env python3
"""Record demo fixtures from the real grounded pipeline (offline, deterministic).

Runs the four sample questions through the actual FastAPI app (hybrid
retrieval -> rerank -> grounded generation with the offline extractive
model) and stores the responses for the static demo. Re-run, then
`python scripts/inline_fonts.py`, after changing retrieval or grounding.
"""
import json
import os
import sys
from pathlib import Path

os.environ["LLM_PROVIDER"] = "mock"
os.environ.pop("OPENAI_API_KEY", None)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import src.api as api  # noqa: E402

QUESTIONS = {
    "q_pricing": "How much does the Team plan cost per user?",
    "q_hotel": "What is the hotel cap per night?",
    "q_oncall": "Who is on-call and how do swaps work?",
    "q_absurd": "Zqxw kvetch blorpt flarnib?",
}


def main() -> None:
    out = ROOT / "demo" / "fixtures"
    with TestClient(api.app) as c:
        for name, q in QUESTIONS.items():
            body = c.post("/query", json={"question": q, "top_k": 5}).json()
            for p in body["passages"]:
                p["source"] = Path(p["source"]).name
            for qt in body["quotes"]:
                qt["source"] = Path(qt["source"]).name
            (out / f"{name}.json").write_text(json.dumps(body, indent=1), encoding="utf-8")
            print(f"{name}: abstained={body['abstained']} quotes={len(body['quotes'])} reason={body['abstain_reason']!r}")


if __name__ == "__main__":
    main()
