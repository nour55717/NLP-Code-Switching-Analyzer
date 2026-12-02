"""Evaluation metrics, paired bootstrap significance, and error-breakdown utilities."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.preprocessing.cleaner import detect_token_script


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level edit distance between two strings."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(preds: Sequence[str], golds: Sequence[str]) -> float:
    """Compute Character Error Rate = sum(edit_dist) / sum(len(gold))."""
    total_edits = 0
    total_chars = 0
    for p, g in zip(preds, golds):
        total_edits += levenshtein_distance(p, g)
        total_chars += max(1, len(g))
    return total_edits / max(1, total_chars)


def compute_lid_metrics(
    y_true_seqs: List[List[str]],
    y_pred_seqs: List[List[str]],
    labels: List[str],
) -> Dict[str, object]:
    """Compute token-level macro-F1, micro-F1 (accuracy), per-class F1, and confusion matrix."""
    y_true = [t for seq in y_true_seqs for t in seq]
    y_pred = [p for seq in y_pred_seqs for p in seq]

    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="micro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    per_class_vals = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class = {lbl: float(val) for lbl, val in zip(labels, per_class_vals)}
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "accuracy": acc,
        "per_class_f1": per_class,
        "confusion_matrix": cm,
        "labels": labels,
        "n_tokens": len(y_true),
    }


def compute_sentiment_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: List[str],
) -> Dict[str, object]:
    """Compute sentence-level macro-F1, accuracy, per-class F1, and confusion matrix."""
    label_ids = list(range(len(labels)))
    macro_f1 = float(f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    per_class_vals = f1_score(y_true, y_pred, labels=label_ids, average=None, zero_division=0)
    per_class = {lbl: float(val) for lbl, val in zip(labels, per_class_vals)}
    cm = confusion_matrix(y_true, y_pred, labels=label_ids).tolist()

    return {
        "macro_f1": macro_f1,
        "accuracy": acc,
        "per_class_f1": per_class,
        "confusion_matrix": cm,
        "labels": labels,
        "n_examples": len(y_true),
    }


def paired_bootstrap_test(
    y_true: Sequence[int | str],
    preds_a: Sequence[int | str],
    preds_b: Sequence[int | str],
    labels: Sequence[int | str],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap significance test comparing macro-F1(preds_b) vs macro-F1(preds_a)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    yt = np.asarray(y_true)
    pa = np.asarray(preds_a)
    pb = np.asarray(preds_b)

    obs_a = float(f1_score(yt, pa, labels=list(labels), average="macro", zero_division=0))
    obs_b = float(f1_score(yt, pb, labels=list(labels), average="macro", zero_division=0))
    obs_diff = obs_b - obs_a

    diffs = []
    wins_b = 0
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        fa = f1_score(yt[idx], pa[idx], labels=list(labels), average="macro", zero_division=0)
        fb = f1_score(yt[idx], pb[idx], labels=list(labels), average="macro", zero_division=0)
        d = fb - fa
        diffs.append(d)
        if d > 0:
            wins_b += 1

    p_value = 2.0 * min(wins_b / n_resamples, 1.0 - wins_b / n_resamples)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "macro_f1_a": obs_a,
        "macro_f1_b": obs_b,
        "diff_b_minus_a": float(obs_diff),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "p_value": float(max(p_value, 1.0 / n_resamples)),
    }


def classify_sentence_switching(tags: List[str]) -> str:
    """Classify sentence switching type: monolingual, inter_or_single_switch, intra_sentential."""
    content_tags = [t for t in tags if t in {"AR", "EN", "lang1", "lang2"}]
    if len(set(content_tags)) <= 1:
        return "monolingual"
    switches = sum(1 for i in range(1, len(content_tags)) if content_tags[i] != content_tags[i - 1])
    if switches == 1:
        return "single_switch"
    return "intra_sentential"


def lid_error_breakdown(
    records: List[dict],
    pred_seqs: List[List[str]],
    labels: List[str],
    train_vocab: Optional[set] = None,
) -> Dict[str, dict]:
    """Break down LID token F1/accuracy by switch boundary, script, dialect, length, OOV, NE."""
    buckets: Dict[str, Tuple[List[str], List[str]]] = defaultdict(lambda: ([], []))

    for rec, preds in zip(records, pred_seqs):
        toks = rec["tokens"]
        golds = rec["lid_tags"]
        raw_tags = rec.get("raw_tags", golds)
        sw_type = classify_sentence_switching(golds)
        len_bucket = "short(<=10)" if len(toks) <= 10 else ("medium(11-25)" if len(toks) <= 25 else "long(>25)")

        for i, (tok, g, p, raw_t) in enumerate(zip(toks, golds, preds, raw_tags)):
            # 1. Switch boundary vs inside span
            prev_g = golds[i - 1] if i > 0 else g
            next_g = golds[i + 1] if i + 1 < len(golds) else g
            is_boundary = (g != prev_g) or (g != next_g)
            b_key = "switch_boundary" if is_boundary else "monolingual_span"
            buckets[f"boundary:{b_key}"][0].append(g)
            buckets[f"boundary:{b_key}"][1].append(p)

            # 2. Sentence switching pattern
            buckets[f"sentence_type:{sw_type}"][0].append(g)
            buckets[f"sentence_type:{sw_type}"][1].append(p)

            # 3. Script
            scr = detect_token_script(tok)
            buckets[f"script:{scr}"][0].append(g)
            buckets[f"script:{scr}"][1].append(p)

            # 4. Dialect / raw LinCE tag where available
            if raw_t in {"lang1", "lang2", "ne", "other"}:
                dialect_name = {
                    "lang1": "MSA(lang1)",
                    "lang2": "Egyptian(lang2)",
                    "ne": "NamedEntity(ne)",
                    "other": "Other(other)",
                }[raw_t]
                buckets[f"raw_tag:{dialect_name}"][0].append(g)
                buckets[f"raw_tag:{dialect_name}"][1].append(p)

            # 5. Sentence length
            buckets[f"length:{len_bucket}"][0].append(g)
            buckets[f"length:{len_bucket}"][1].append(p)

            # 6. OOV status
            if train_vocab is not None:
                oov_key = "in_vocab" if tok in train_vocab else "OOV"
                buckets[f"vocab:{oov_key}"][0].append(g)
                buckets[f"vocab:{oov_key}"][1].append(p)

    summary: Dict[str, dict] = {}
    for k, (yt, yp) in sorted(buckets.items()):
        present = sorted(set(yt))
        summary[k] = {
            "n_tokens": len(yt),
            "accuracy": float(accuracy_score(yt, yp)),
            "macro_f1": float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)),
        }
    return summary
