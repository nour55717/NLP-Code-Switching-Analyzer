"""Phase 1: Data cleaning, split generation, EDA statistics, and visualizations."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.datasets import (
    PROCESSED_DIR,
    RAW_DIR,
    build_all_processed_splits,
    load_jsonl,
)
from src.preprocessing.cleaner import PreprocessConfig, detect_token_script, preprocess_tokens

ROOT_DIR = Path(__file__).resolve().parents[2]
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "results"


def compute_switch_stats(records: List[dict]) -> Dict[str, object]:
    """Compute code-switching points per sentence and relative positions."""
    switches_per_sent: List[int] = []
    rel_positions: List[float] = []
    sent_types: Counter[str] = Counter()

    for rec in records:
        tags = rec["lid_tags"]
        # Focus on language-bearing tags (AR vs EN) or MSA vs EA on lid_msaea
        seq = [t for t in tags if t in {"AR", "EN"}]
        if len(set(seq)) <= 1:
            sent_types["monolingual"] += 1
            switches_per_sent.append(0)
            continue
        sw = 0
        for i in range(1, len(seq)):
            if seq[i] != seq[i - 1]:
                sw += 1
                rel_positions.append(i / max(1, len(seq) - 1))
        switches_per_sent.append(sw)
        sent_types["single_switch" if sw == 1 else "multi_switch"] += 1

    return {
        "mean_switches_per_sentence": float(np.mean(switches_per_sent)) if switches_per_sent else 0.0,
        "max_switches_per_sentence": int(max(switches_per_sent)) if switches_per_sent else 0,
        "sentence_switching_types": dict(sent_types),
        "switches_per_sent_hist": switches_per_sent,
        "relative_switch_positions": rel_positions,
    }


def run_eda() -> Dict[str, object]:
    """Execute Phase 1 EDA, generate all required charts, and save eda_summary.json."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = build_all_processed_splits(raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR, seed=42)

    lid_all = (
        load_jsonl(PROCESSED_DIR / "lid_train.jsonl")
        + load_jsonl(PROCESSED_DIR / "lid_dev.jsonl")
        + load_jsonl(PROCESSED_DIR / "lid_test.jsonl")
    )
    sent_all = (
        load_jsonl(PROCESSED_DIR / "sent_train.jsonl")
        + load_jsonl(PROCESSED_DIR / "sent_dev.jsonl")
        + load_jsonl(PROCESSED_DIR / "sent_test.jsonl")
    )

    # Token & sentence label distributions
    lid_tok_counts = Counter(t for r in lid_all for t in r["lid_tags"])
    raw_msaea_counts = Counter(
        t for r in lid_all if r["source"] == "lince_msaea" for t in r["raw_tags"]
    )
    sent_lbl_counts = Counter(r["sentiment"] for r in sent_all)

    # Script distribution across LID & Sentiment tokens
    lid_scripts = Counter(detect_token_script(tok) for r in lid_all for tok in r["tokens"])
    sent_scripts = Counter(detect_token_script(tok) for r in sent_all for tok in r["tokens"])

    # Sentence lengths
    lid_lengths = [len(r["tokens"]) for r in lid_all]
    sent_lengths = [len(r["tokens"]) for r in sent_all]

    # Code-switching stats
    sw_stats = compute_switch_stats(lid_all)

    # Top Franco tokens from tweets after masking URLs/@mentions
    prep_cfg = PreprocessConfig()
    franco_counter: Counter[str] = Counter()
    for r in lid_all + sent_all:
        for tok in preprocess_tokens(r["tokens"], prep_cfg):
            if tok.startswith("#") or tok in {"<URL>", "<USER>"}:
                continue
            if detect_token_script(tok) == "franco":
                franco_counter[tok.lower()] += 1

    # ---------------- Plot 1: Label Distributions ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].bar(lid_tok_counts.keys(), lid_tok_counts.values(), color=["#2E86AB", "#F18F01", "#6C757D"])
    axes[0].set_title("LID Token Label Distribution (Unified)")
    axes[0].set_ylabel("Token Count")

    axes[1].bar(raw_msaea_counts.keys(), raw_msaea_counts.values(), color="#3B7A57")
    axes[1].set_title("LinCE MSA-EA Original Tag Counts")
    axes[1].tick_params(axis="x", rotation=25)

    axes[2].bar(sent_lbl_counts.keys(), sent_lbl_counts.values(), color=["#C73E1D", "#6C757D", "#2E86AB"])
    axes[2].set_title("ArSAS Sentiment Label Distribution")
    axes[2].set_ylabel("Sentence Count")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_label_distributions.png", dpi=180)
    plt.close()

    # ---------------- Plot 2: Sentence Lengths & Script Ratios ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].hist(lid_lengths, bins=30, alpha=0.7, label="LID (LinCE+BAEC)", color="#2E86AB")
    axes[0].hist(sent_lengths, bins=30, alpha=0.6, label="Sentiment (ArSAS)", color="#F18F01")
    axes[0].set_title("Sentence Length Distribution (Tokens)")
    axes[0].set_xlabel("Tokens per Sentence")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    script_keys = ["arabic", "latin", "franco", "digit", "punct_other"]
    lid_tot = max(1, sum(lid_scripts.values()))
    sent_tot = max(1, sum(sent_scripts.values()))
    x = np.arange(len(script_keys))
    w = 0.35
    axes[1].bar(x - w / 2, [100 * lid_scripts[k] / lid_tot for k in script_keys], width=w, label="LID")
    axes[1].bar(x + w / 2, [100 * sent_scripts[k] / sent_tot for k in script_keys], width=w, label="Sentiment")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(script_keys, rotation=20)
    axes[1].set_ylabel("Percentage of Tokens (%)")
    axes[1].set_title("Script Composition Across Datasets")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_lengths_and_scripts.png", dpi=180)
    plt.close()

    # ---------------- Plot 3: Code-Switch Point Statistics ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    sw_counts = Counter(sw_stats["switches_per_sent_hist"])
    xs = sorted(sw_counts.keys())[:10]
    axes[0].bar([str(k) for k in xs], [sw_counts[k] for k in xs], color="#5C4D7D")
    axes[0].set_title("Code-Switch Points per Sentence (AR <-> EN)")
    axes[0].set_xlabel("Number of Switches")
    axes[0].set_ylabel("Sentence Count")

    if sw_stats["relative_switch_positions"]:
        axes[1].hist(sw_stats["relative_switch_positions"], bins=15, color="#D1495B", edgecolor="white")
    axes[1].set_title("Relative Position of Switch Points in Sentence")
    axes[1].set_xlabel("Normalized Position (0 = Start, 1 = End)")
    axes[1].set_ylabel("Switch Frequency")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_switch_points.png", dpi=180)
    plt.close()

    eda_out = {
        "dataset_summary": summary,
        "lid_token_counts": dict(lid_tok_counts),
        "raw_msaea_tag_counts": dict(raw_msaea_counts),
        "sentiment_label_counts": dict(sent_lbl_counts),
        "lid_script_counts": dict(lid_scripts),
        "sent_script_counts": dict(sent_scripts),
        "lid_length_mean": float(np.mean(lid_lengths)),
        "lid_length_p95": float(np.percentile(lid_lengths, 95)),
        "sent_length_mean": float(np.mean(sent_lengths)),
        "sent_length_p95": float(np.percentile(sent_lengths, 95)),
        "switch_point_stats": {
            "mean_switches_per_sentence": sw_stats["mean_switches_per_sentence"],
            "max_switches_per_sentence": sw_stats["max_switches_per_sentence"],
            "sentence_switching_types": sw_stats["sentence_switching_types"],
        },
        "top_franco_tokens": franco_counter.most_common(25),
    }

    (RESULTS_DIR / "eda_summary.json").write_text(
        json.dumps(eda_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[EDA complete] Saved figures and results/eda_summary.json")
    return eda_out


if __name__ == "__main__":
    run_eda()
