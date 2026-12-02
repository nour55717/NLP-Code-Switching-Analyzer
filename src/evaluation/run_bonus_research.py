"""Bonus B3 Research: Zero-shot cross-pair transfer & synthetic switching-ratio robustness."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from src.utils.hf_env import configure_hf_cache

configure_hf_cache(offline=True)
from transformers import AutoTokenizer

from src.data.datasets import LID_ID2LABEL, LID_LABELS, PROCESSED_DIR, load_jsonl
from src.evaluation.metrics import compute_lid_metrics
from src.evaluation.run_full_eval import (
    predict_multitask_on_records,
    predict_pretrained_on_records,
    predict_scratch_on_records,
)
from src.models.finetune_encoder import PretrainedTaskModel, decode_subword_preds_to_words
from src.normalization.arabizi import ArabiziNormalizer
from src.training.trainer import CHECKPOINTS_DIR, FIGURES_DIR, RESULTS_DIR, get_device

# Small bilingual Arabic <-> English replacement dictionary for controlled synthetic code-switching
AR_EN_GLOSSARY: Dict[str, str] = {
    "في": "in",
    "على": "on",
    "من": "from",
    "مع": "with",
    "عن": "about",
    "الي": "to",
    "إلى": "to",
    "هذا": "this",
    "هذه": "this",
    "كان": "was",
    "كانت": "was",
    "جدا": "very",
    "اليوم": "today",
    "الفيلم": "movie",
    "المشروع": "project",
    "الوقت": "time",
    "الناس": "people",
    "مصر": "Egypt",
    "العالم": "world",
    "الحياة": "life",
    "جميل": "beautiful",
    "رائع": "amazing",
    "ممتاز": "excellent",
    "سعيد": "happy",
    "حزين": "sad",
    "سيء": "bad",
    "مشكلة": "problem",
    "برنامج": "program",
    "سؤال": "question",
    "جديد": "new",
    "كبير": "big",
    "صغير": "small",
    "افضل": "better",
    "أفضل": "better",
    "لا": "not",
    "مش": "not",
    "عايز": "want",
    "حاجة": "thing",
    "كويس": "good",
    "وحش": "bad",
    "مهم": "important",
    "سريع": "fast",
    "بطيء": "slow",
    "العمل": "work",
    "الجامعة": "university",
    "الامتحان": "exam",
    "التطبيق": "app",
    "شكرا": "thanks",
    "والله": "really",
}


def run_zero_shot_transfer() -> Dict[str, object]:
    """Evaluate Arabic-English trained Models 1 & 2 zero-shot on LinCE Hin-En and Spa-En."""
    normalizer = ArabiziNormalizer.from_lexicon_file(PROCESSED_DIR / "arabizi_lexicon.json")
    hin_recs = load_jsonl(PROCESSED_DIR / "zs_hineng.jsonl")
    spa_recs = load_jsonl(PROCESSED_DIR / "zs_spaeng.jsonl")

    # Map unified predictions (AR->LANG_A, EN->LANG_B, OTHER_NE->OTHER_NE) to structural tags
    # so we can measure what transfers (English + NE/punct boundaries) vs what fails (Hindi/Spanish L2).
    def to_structural(preds: List[List[str]]) -> List[List[str]]:
        m = {"AR": "LANG_A", "EN": "LANG_B", "OTHER_NE": "OTHER_NE"}
        return [[m[p] for p in seq] for seq in preds]

    zs_results: Dict[str, object] = {}
    models = [
        ("Model1_Scratch", "scratch", CHECKPOINTS_DIR / "model1_lid_seed42"),
        ("Model2_XLMR", "pretrained", CHECKPOINTS_DIR / "model2_xlmr_lid_seed42"),
        ("Model2_mBERT", "pretrained", CHECKPOINTS_DIR / "model2_mbert_lid_seed42"),
        ("Model3_Multitask", "multitask", CHECKPOINTS_DIR / "model3_fixed_seed42"),
    ]
    struct_labels = ["LANG_A", "LANG_B", "OTHER_NE"]

    for name, kind, ckpt_dir in models:
        if not (ckpt_dir / "best.pt").exists():
            continue
        zs_results[name] = {}
        for pair_name, recs in [("hin_eng", hin_recs), ("spa_eng", spa_recs)]:
            if kind == "scratch":
                preds, _ = predict_scratch_on_records(ckpt_dir, "lid", recs, normalizer)
            elif kind == "pretrained":
                preds = predict_pretrained_on_records(ckpt_dir, "lid", recs, normalizer)
            else:
                preds, _ = predict_multitask_on_records(ckpt_dir, recs, normalizer)

            # Evaluate both structural 3-class and raw EN/OTHER_NE transfer
            golds_struct = [r["zs_tags"] for r in recs]
            preds_struct = to_structural(preds)
            zs_results[name][pair_name] = compute_lid_metrics(golds_struct, preds_struct, struct_labels)

    return zs_results


def synthesize_switched_records(
    records: List[dict], ratio: float, seed: int = 42
) -> List[dict]:
    """Swap Arabic tokens with English glossary translations at controlled rate (0.0 .. 0.5)."""
    rng = random.Random(seed)
    out = []
    for rec in records:
        new_toks = []
        new_tags = []
        for tok, tag in zip(rec["tokens"], rec["lid_tags"]):
            if tag == "AR" and tok in AR_EN_GLOSSARY and rng.random() < ratio:
                new_toks.append(AR_EN_GLOSSARY[tok])
                new_tags.append("EN")
            else:
                new_toks.append(tok)
                new_tags.append(tag)
        copy_r = dict(rec)
        copy_r["tokens"] = new_toks
        copy_r["lid_tags"] = new_tags
        out.append(copy_r)
    return out


def run_robustness_study() -> Dict[str, object]:
    """Measure LID macro-F1 degradation as synthetic switching ratio increases from 0% to 50%."""
    normalizer = ArabiziNormalizer.from_lexicon_file(PROCESSED_DIR / "arabizi_lexicon.json")
    lid_test = load_jsonl(PROCESSED_DIR / "lid_test.jsonl")
    ratios = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    models = [
        ("Model1_Scratch", "scratch", CHECKPOINTS_DIR / "model1_lid_seed42"),
        ("Model2_XLMR", "pretrained", CHECKPOINTS_DIR / "model2_xlmr_lid_seed42"),
        ("Model2_MARBERTv2", "pretrained", CHECKPOINTS_DIR / "model2_marbert_lid_seed42"),
        ("Model3_Multitask", "multitask", CHECKPOINTS_DIR / "model3_fixed_seed42"),
    ]

    curve: Dict[str, Dict[str, float]] = {}
    for name, kind, ckpt_dir in models:
        if not (ckpt_dir / "best.pt").exists():
            continue
        curve[name] = {}
        for r in ratios:
            syn_recs = synthesize_switched_records(lid_test, ratio=r, seed=42)
            if kind == "scratch":
                preds, _ = predict_scratch_on_records(ckpt_dir, "lid", syn_recs, normalizer)
            elif kind == "pretrained":
                preds = predict_pretrained_on_records(ckpt_dir, "lid", syn_recs, normalizer)
            else:
                preds, _ = predict_multitask_on_records(ckpt_dir, syn_recs, normalizer)
            m = compute_lid_metrics([x["lid_tags"] for x in syn_recs], preds, LID_LABELS)
            curve[name][f"{int(r*100)}%"] = m["macro_f1"]

    if curve:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        pct_vals = [int(r * 100) for r in ratios]
        for name, vals in curve.items():
            ax.plot(pct_vals, [vals[f"{p}%"] for p in pct_vals], marker="o", label=name)
        ax.set_xlabel("Synthetic Code-Switching Injection Ratio (%)")
        ax.set_ylabel("LID Token Macro-F1")
        ax.set_title("Robustness Curve: Performance vs. Code-Switching Ratio")
        ax.set_ylim(0.3, 1.02)
        ax.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "robustness_switching_ratio.png", dpi=180)
        plt.close()

    return curve


def run_bonus_research() -> Dict[str, object]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "zero_shot_transfer": run_zero_shot_transfer(),
        "switching_robustness": run_robustness_study(),
    }
    (RESULTS_DIR / "bonus_research.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[bonus research complete] Saved results/bonus_research.json")
    return out


if __name__ == "__main__":
    run_bonus_research()
