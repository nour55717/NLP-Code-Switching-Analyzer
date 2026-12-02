"""Evaluate the Documentation RAG pipeline on 18 Q&A pairs (15 answerable + 3 out-of-scope)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from src.rag.pipeline import DocumentationRAG

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"

RAG_EVAL_SET: List[Dict[str, object]] = [
    {"q": "What does the AR language tag cover?", "expected_file": "user_guide.md", "should_abstain": False},
    {"q": "How does the app handle named entities like Cairo or Netflix?", "expected_file": "user_guide.md", "should_abstain": False},
    {"q": "Can I upload a CSV or TXT file for batch analysis?", "expected_file": "user_guide.md", "should_abstain": False},
    {"q": "How can I compare Model 1, Model 2, and Model 3 side by side?", "expected_file": "user_guide.md", "should_abstain": False},
    {"q": "What sentiment labels does the system predict?", "expected_file": "user_guide.md", "should_abstain": False},
    {"q": "How is Model 1 implemented without nn.Transformer?", "expected_file": "models_and_limitations.md", "should_abstain": False},
    {"q": "Why does Model 1 include a Char-CNN branch?", "expected_file": "models_and_limitations.md", "should_abstain": False},
    {"q": "Which pretrained backbones are supported in Model 2?", "expected_file": "models_and_limitations.md", "should_abstain": False},
    {"q": "How does Model 3 train LID and sentiment jointly?", "expected_file": "models_and_limitations.md", "should_abstain": False},
    {"q": "What are the main limitations of the system?", "expected_file": "models_and_limitations.md", "should_abstain": False},
    {"q": "How do I launch the Streamlit web application?", "expected_file": "faq.md", "should_abstain": False},
    {"q": "What happens if a model checkpoint file is missing?", "expected_file": "faq.md", "should_abstain": False},
    {"q": "Why are English words like movie not transliterated to Arabic?", "expected_file": "faq.md", "should_abstain": False},
    {"q": "How does the documentation RAG chatbot retrieve and verify answers?", "expected_file": "faq.md", "should_abstain": False},
    {"q": "ما هي اللغات التي يدعمها الشات بوت؟", "expected_file": "faq.md", "should_abstain": False},
    # Out-of-scope / unanswerable probes to verify abstention
    {"q": "What is the weather forecast in Tokyo tomorrow?", "expected_file": None, "should_abstain": True},
    {"q": "Who won the 2022 FIFA World Cup final?", "expected_file": None, "should_abstain": True},
    {"q": "How do I bake a chocolate cake from scratch?", "expected_file": None, "should_abstain": True},
]


def evaluate_rag() -> Dict[str, object]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rag = DocumentationRAG()

    in_scope = [x for x in RAG_EVAL_SET if not x["should_abstain"]]
    oos = [x for x in RAG_EVAL_SET if x["should_abstain"]]

    hits_at_3 = 0
    grounded_ok = 0
    qa_logs = []

    for item in in_scope:
        res = rag.answer(str(item["q"]), top_k=3)
        files = [r["source_file"] for r in res["retrieved"]]
        hit = item["expected_file"] in files
        if hit:
            hits_at_3 += 1
        if res["grounded"] and not res["abstained"]:
            grounded_ok += 1
        qa_logs.append(
            {
                "query": item["q"],
                "expected_file": item["expected_file"],
                "retrieved_files": files,
                "hit_at_3": hit,
                "top_score": res["top_score"],
                "abstained": res["abstained"],
                "answer": res["answer"],
            }
        )

    oos_abstained = 0
    for item in oos:
        res = rag.answer(str(item["q"]), top_k=3)
        if res["abstained"]:
            oos_abstained += 1
        qa_logs.append(
            {
                "query": item["q"],
                "expected_file": None,
                "retrieved_files": [r["source_file"] for r in res["retrieved"]],
                "hit_at_3": None,
                "top_score": res["top_score"],
                "abstained": res["abstained"],
                "answer": res["answer"],
            }
        )

    metrics = {
        "n_total_queries": len(RAG_EVAL_SET),
        "n_in_scope": len(in_scope),
        "n_out_of_scope": len(oos),
        "retrieval_hit_rate_at_3": hits_at_3 / max(1, len(in_scope)),
        "in_scope_grounded_rate": grounded_ok / max(1, len(in_scope)),
        "oos_abstention_rate": oos_abstained / max(1, len(oos)),
        "qa_examples": qa_logs,
    }
    (RESULTS_DIR / "rag_eval.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "[RAG eval]",
        json.dumps({k: v for k, v in metrics.items() if k != "qa_examples"}, indent=2),
    )
    return metrics


if __name__ == "__main__":
    evaluate_rag()
