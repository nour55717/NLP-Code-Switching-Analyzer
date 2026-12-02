"""Evaluate the Franco/Arabizi normalizer on held-out gold pairs (Exact-Match & CER)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.evaluation.metrics import compute_cer
from src.normalization.arabizi import ArabiziNormalizer, rule_based_transliterate
from src.preprocessing.cleaner import PreprocessConfig, normalize_arabic_orthography

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"


def _norm_ar(text: str) -> str:
    cfg = PreprocessConfig(
        normalize_alef=True, normalize_alef_maqsura=True, remove_tatweel=True, remove_diacritics=True
    )
    return normalize_arabic_orthography(str(text).strip(), cfg)


def evaluate_normalizer(
    test_csv: Path = PROCESSED_DIR / "arabizi_test.csv",
    lexicon_path: Path = PROCESSED_DIR / "arabizi_lexicon.json",
    out_path: Path = RESULTS_DIR / "normalizer_eval.json",
) -> Dict[str, object]:
    """Compare three normalizer variants on held-out gold Arabizi->Arabic pairs."""
    df = pd.read_csv(test_csv)
    inputs = df["Arabize"].astype(str).tolist()
    golds_raw = df["Arabic"].astype(str).tolist()
    golds = [_norm_ar(g) for g in golds_raw]

    # Variant 1: Rule-based baseline only
    preds_rule = [_norm_ar(rule_based_transliterate(x)) for x in inputs]

    # Variant 2: Lexicon + Rule fallback (no fuzzy ranker)
    norm_lex = ArabiziNormalizer.from_lexicon_file(lexicon_path, use_ranker=False)
    preds_lex = [_norm_ar(norm_lex.transliterate_known_franco(x).normalized) for x in inputs]

    # Variant 3: Lexicon + Nearest-Candidate Ranker + Rule fallback
    norm_rank = ArabiziNormalizer.from_lexicon_file(lexicon_path, use_ranker=True, ranker_threshold=0.86)
    preds_rank = [_norm_ar(norm_rank.transliterate_known_franco(x).normalized) for x in inputs]

    def score(preds: List[str]) -> Dict[str, float]:
        em = sum(1 for p, g in zip(preds, golds) if p == g) / max(1, len(golds))
        cer = compute_cer(preds, golds)
        return {"exact_match": float(em), "cer": float(cer), "n_pairs": len(golds)}

    examples = []
    for x, g, pr, pl, pk in list(zip(inputs, golds, preds_rule, preds_lex, preds_rank))[:20]:
        examples.append(
            {
                "arabizi": x,
                "gold_arabic": g,
                "rule_only": pr,
                "lexicon_rule": pl,
                "lexicon_ranker_rule": pk,
            }
        )

    res = {
        "rule_only": score(preds_rule),
        "lexicon_plus_rule": score(preds_lex),
        "lexicon_plus_ranker_plus_rule": score(preds_rank),
        "examples": examples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[normalizer eval]", json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=2))
    return res


if __name__ == "__main__":
    evaluate_normalizer()
