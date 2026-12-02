"""Phase 3: Tokenizer study (Model 1 OOV raw vs normalized + HF subword fertility)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.utils.hf_env import configure_hf_cache

configure_hf_cache(offline=True)
from transformers import AutoTokenizer

from src.data.datasets import PROCESSED_DIR, load_jsonl
from src.normalization.arabizi import ArabiziNormalizer
from src.preprocessing.cleaner import PreprocessConfig, detect_token_script, preprocess_tokens
from src.tokenization.word_char import WordVocab

ROOT_DIR = Path(__file__).resolve().parents[2]
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "results"

BACKBONES = [
    ("XLM-R", "xlm-roberta-base"),
    ("MARBERTv2", "UBC-NLP/MARBERTv2"),
    ("mBERT", "bert-base-multilingual-cased"),
]


def _word_fertility(tokenizer, words: List[str]) -> List[int]:
    return [max(1, len(tokenizer.tokenize(w))) for w in words]


def run_tokenization_study() -> Dict[str, object]:
    """Quantify Model 1 OOV rates and subword fertility across Arabic, Franco, and English."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    lid_train = load_jsonl(PROCESSED_DIR / "lid_train.jsonl")
    lid_dev = load_jsonl(PROCESSED_DIR / "lid_dev.jsonl")
    lid_test = load_jsonl(PROCESSED_DIR / "lid_test.jsonl")
    sent_train = load_jsonl(PROCESSED_DIR / "sent_train.jsonl")
    sent_dev = load_jsonl(PROCESSED_DIR / "sent_dev.jsonl")

    cfg = PreprocessConfig()
    normalizer = ArabiziNormalizer.from_lexicon_file(PROCESSED_DIR / "arabizi_lexicon.json")

    def prep_seqs(recs, normalize_franco: bool):
        seqs = []
        for r in recs:
            toks = preprocess_tokens(r["tokens"], cfg)
            if normalize_franco:
                toks, _ = normalizer.normalize_tokens(toks)
            seqs.append(toks)
        return seqs

    # 1. Model 1 WordVocab OOV Study (raw preprocessed vs Franco-normalized)
    lid_tr_raw = prep_seqs(lid_train, False)
    lid_dv_raw = prep_seqs(lid_dev, False)
    lid_te_raw = prep_seqs(lid_test, False)

    lid_tr_norm = prep_seqs(lid_train, True)
    lid_dv_norm = prep_seqs(lid_dev, True)
    lid_te_norm = prep_seqs(lid_test, True)

    sent_tr_raw = prep_seqs(sent_train, False)
    sent_dv_raw = prep_seqs(sent_dev, False)
    sent_tr_norm = prep_seqs(sent_train, True)
    sent_dv_norm = prep_seqs(sent_dev, True)

    vocab_raw = WordVocab.build(lid_tr_raw + sent_tr_raw, min_freq=2)
    vocab_norm = WordVocab.build(lid_tr_norm + sent_tr_norm, min_freq=2)

    oov_report = {
        "vocab_size_raw": len(vocab_raw),
        "vocab_size_norm": len(vocab_norm),
        "lid_dev_raw": vocab_raw.oov_rate(lid_dv_raw),
        "lid_dev_norm": vocab_norm.oov_rate(lid_dv_norm),
        "lid_test_raw": vocab_raw.oov_rate(lid_te_raw),
        "lid_test_norm": vocab_norm.oov_rate(lid_te_norm),
        "sent_dev_raw": vocab_raw.oov_rate(sent_dv_raw),
        "sent_dev_norm": vocab_norm.oov_rate(sent_dv_norm),
    }

    # 2. Subword Fertility Study across Arabic, Franco, and English tokens
    # Collect representative tokens from data + canonical Franco-English examples
    arabic_words: List[str] = []
    english_words: List[str] = []
    franco_words: List[str] = []

    for r in lid_dev + sent_dev:
        for tok in preprocess_tokens(r["tokens"], cfg):
            if tok in {"<URL>", "<USER>"} or tok.startswith("#"):
                continue
            scr = detect_token_script(tok)
            if scr == "arabic" and len(arabic_words) < 600:
                arabic_words.append(tok)
            elif scr == "latin" and len(english_words) < 600:
                english_words.append(tok)

    # Use verified real Arabizi tokens from held-out arabizi_test.csv for Franco fertility
    az_test_path = PROCESSED_DIR / "arabizi_test.csv"
    if az_test_path.exists():
        import pandas as pd
        az_df = pd.read_csv(az_test_path)
        for w in az_df["Arabize"].astype(str).tolist()[:600]:
            w_clean = w.strip()
            if w_clean:
                franco_words.append(w_clean)

    franco_normalized_words = [normalizer.transliterate_known_franco(w).normalized for w in franco_words]

    fertility_results: Dict[str, dict] = {}
    probe_words = ["الفيلم", "كانت", "gamda", "gedaaaan", "3ayez", "7aga", "movie", "amazing"]
    probe_examples: Dict[str, dict] = {w: {} for w in probe_words}

    for short_name, model_id in BACKBONES:
        tok = AutoTokenizer.from_pretrained(model_id)
        f_ar = _word_fertility(tok, arabic_words)
        f_en = _word_fertility(tok, english_words)
        f_fr_raw = _word_fertility(tok, franco_words)
        f_fr_norm = _word_fertility(tok, franco_normalized_words)

        fertility_results[short_name] = {
            "model_id": model_id,
            "vocab_size": tok.vocab_size,
            "arabic_mean_subwords": float(np.mean(f_ar)),
            "english_mean_subwords": float(np.mean(f_en)),
            "franco_raw_mean_subwords": float(np.mean(f_fr_raw)),
            "franco_normalized_mean_subwords": float(np.mean(f_fr_norm)),
        }
        for w in probe_words:
            probe_examples[w][short_name] = {
                "raw_pieces": tok.tokenize(w),
                "norm_word": normalizer.normalize_token(w).normalized,
                "norm_pieces": tok.tokenize(normalizer.normalize_token(w).normalized),
            }

    # Plot Subword Fertility
    categories = ["Arabic", "English", "Franco (Raw)", "Franco (Normalized)"]
    x = np.arange(len(categories))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for idx, (short_name, _) in enumerate(BACKBONES):
        d = fertility_results[short_name]
        vals = [
            d["arabic_mean_subwords"],
            d["english_mean_subwords"],
            d["franco_raw_mean_subwords"],
            d["franco_normalized_mean_subwords"],
        ]
        ax.bar(x + (idx - 1) * width, vals, width=width, label=short_name)

    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Mean Subwords per Word (Fertility)")
    ax.set_title("Tokenizer Fertility Across Scripts and Effect of Franco Normalization")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "tokenizer_fertility.png", dpi=180)
    plt.close()

    study_out = {
        "oov_report": oov_report,
        "fertility": fertility_results,
        "probe_examples": probe_examples,
    }
    (RESULTS_DIR / "tokenization_study.json").write_text(
        json.dumps(study_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[tokenization study] Saved figures/tokenizer_fertility.png and results/tokenization_study.json")
    return study_out


if __name__ == "__main__":
    run_tokenization_study()
