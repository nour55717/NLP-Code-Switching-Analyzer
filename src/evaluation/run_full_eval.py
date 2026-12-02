"""Phase 7: Error analysis, qualitative examples, OOD self-annotated eval, and attention heatmap."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from src.utils.hf_env import configure_hf_cache

configure_hf_cache(offline=True)
from transformers import AutoTokenizer

from src.data.datasets import (
    LID_ID2LABEL,
    LID_LABEL2ID,
    LID_LABELS,
    PROCESSED_DIR,
    SENT_ID2LABEL,
    SENT_LABELS,
    load_jsonl,
)
from src.evaluation.metrics import (
    compute_lid_metrics,
    compute_sentiment_metrics,
    lid_error_breakdown,
    paired_bootstrap_test,
)
from src.models.finetune_encoder import PretrainedTaskModel, decode_subword_preds_to_words
from src.models.multitask import MultitaskEncoderModel
from src.models.scratch_transformer import ScratchTransformerModel
from src.normalization.arabizi import ArabiziNormalizer
from src.preprocessing.cleaner import PreprocessConfig, preprocess_tokens
from src.tokenization.word_char import CharVocab, WordVocab, batch_encode_scratch
from src.training.trainer import CHECKPOINTS_DIR, FIGURES_DIR, RESULTS_DIR, get_device

ROOT_DIR = Path(__file__).resolve().parents[2]
SELF_JSONL = ROOT_DIR / "data" / "self_annotated" / "self_annotated.jsonl"


def _prep_record_tokens(
    records: List[dict], use_norm: bool, normalizer: ArabiziNormalizer
) -> Tuple[List[List[str]], List[List[str]]]:
    cfg = PreprocessConfig()
    raw_seqs, norm_seqs = [], []
    for r in records:
        toks = preprocess_tokens(r["tokens"], cfg)
        raw_seqs.append(toks)
        if use_norm:
            ntoks, _ = normalizer.normalize_tokens(toks)
            norm_seqs.append(ntoks)
        else:
            norm_seqs.append(toks)
    return raw_seqs, norm_seqs


def predict_scratch_on_records(
    ckpt_dir: Path, task: str, records: List[dict], normalizer: ArabiziNormalizer
) -> Tuple[List, Optional[List[np.ndarray]]]:
    device = get_device()
    ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True)
    cfg = ckpt["config"]
    word_vocab = WordVocab.load(ckpt_dir / "word_vocab.json")
    char_path = ckpt_dir / "char_vocab.json"
    char_vocab = CharVocab.load(char_path) if char_path.exists() and cfg["use_char_features"] else None

    model = ScratchTransformerModel(
        vocab_size=cfg["vocab_size"],
        num_lid_labels=len(LID_LABELS),
        num_sent_labels=len(SENT_LABELS),
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        d_ff=cfg["d_ff"],
        dropout=0.0,
        max_len=cfg["max_len"],
        norm_first=cfg["norm_first"],
        pos_encoding=cfg["pos_encoding"],
        use_char_features=cfg["use_char_features"],
        char_vocab_size=cfg["char_vocab_size"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _, seqs = _prep_record_tokens(records, cfg.get("use_franco_normalization", True), normalizer)
    max_seq = cfg["max_len"] - 8
    input_ids, mask, char_ids = batch_encode_scratch(
        seqs, word_vocab, max_len=max_seq, char_vocab=char_vocab, max_char_len=cfg.get("max_char_len", 16)
    )

    preds = []
    with torch.no_grad():
        for start in range(0, len(records), 64):
            b_ids = input_ids[start : start + 64].to(device)
            b_mask = mask[start : start + 64].to(device)
            b_cids = char_ids[start : start + 64].to(device) if char_ids is not None else None
            if task == "lid":
                logits = model.forward_lid(b_ids, b_mask, char_ids=b_cids)
                p_mat = logits.argmax(dim=-1).cpu().tolist()
                for i, rec in enumerate(records[start : start + 64]):
                    n_tok = len(rec["tokens"])
                    p_seq = [LID_ID2LABEL[p] for p in p_mat[i][: min(n_tok, max_seq)]]
                    if len(p_seq) < n_tok:
                        p_seq.extend(["OTHER_NE"] * (n_tok - len(p_seq)))
                    preds.append(p_seq)
            else:
                logits = model.forward_sentiment(b_ids, b_mask, char_ids=b_cids)
                preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return preds, None


def predict_pretrained_on_records(
    ckpt_dir: Path, task: str, records: List[dict], normalizer: ArabiziNormalizer
) -> List:
    device = get_device()
    ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True)
    model_name = ckpt["model_name"]
    max_len = ckpt.get("max_len", 128)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    num_labels = len(LID_LABELS) if task == "lid" else len(SENT_LABELS)
    model = PretrainedTaskModel(model_name=model_name, task=task, num_labels=num_labels, dropout=0.0).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _, seqs = _prep_record_tokens(records, ckpt.get("use_franco_normalization", True), normalizer)
    preds = []
    with torch.no_grad():
        for start in range(0, len(records), 32):
            b_seqs = seqs[start : start + 32]
            enc = tokenizer(
                b_seqs, is_split_into_words=True, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            logits = model(ids, mask)
            if task == "lid":
                sub_p = logits.argmax(dim=-1).cpu().tolist()
                for i, tok_seq in enumerate(b_seqs):
                    wp = decode_subword_preds_to_words(sub_p[i], enc.word_ids(batch_index=i), len(tok_seq), 0)
                    preds.append([LID_ID2LABEL[p] for p in wp])
            else:
                preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return preds


def predict_multitask_on_records(
    ckpt_dir: Path, records: List[dict], normalizer: ArabiziNormalizer
) -> Tuple[List[List[str]], List[int]]:
    device = get_device()
    ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True)
    model_name = ckpt["model_name"]
    max_len = ckpt.get("max_len", 128)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = MultitaskEncoderModel(
        model_name=model_name,
        num_lid_labels=len(LID_LABELS),
        num_sent_labels=len(SENT_LABELS),
        dropout=0.0,
        loss_weighting=ckpt.get("loss_weighting", "fixed"),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _, seqs = _prep_record_tokens(records, ckpt.get("use_franco_normalization", True), normalizer)
    lid_preds, sent_preds = [], []
    with torch.no_grad():
        for start in range(0, len(records), 32):
            b_seqs = seqs[start : start + 32]
            enc = tokenizer(
                b_seqs, is_split_into_words=True, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            l_logits, s_logits = model(ids, mask)
            sub_p = l_logits.argmax(dim=-1).cpu().tolist()
            for i, tok_seq in enumerate(b_seqs):
                wp = decode_subword_preds_to_words(sub_p[i], enc.word_ids(batch_index=i), len(tok_seq), 0)
                lid_preds.append([LID_ID2LABEL[p] for p in wp])
            sent_preds.extend(s_logits.argmax(dim=-1).cpu().tolist())
    return lid_preds, sent_preds


def plot_scratch_attention_heatmap(ckpt_dir: Path, normalizer: ArabiziNormalizer) -> None:
    """Plot layer-1 head-averaged self-attention heatmap for 'el movie كانت gamda gedan'."""
    device = get_device()
    ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True)
    cfg = ckpt["config"]
    word_vocab = WordVocab.load(ckpt_dir / "word_vocab.json")
    char_path = ckpt_dir / "char_vocab.json"
    char_vocab = CharVocab.load(char_path) if char_path.exists() and cfg["use_char_features"] else None

    model = ScratchTransformerModel(
        vocab_size=cfg["vocab_size"],
        num_lid_labels=len(LID_LABELS),
        num_sent_labels=len(SENT_LABELS),
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        d_ff=cfg["d_ff"],
        dropout=0.0,
        max_len=cfg["max_len"],
        norm_first=cfg["norm_first"],
        pos_encoding=cfg["pos_encoding"],
        use_char_features=cfg["use_char_features"],
        char_vocab_size=cfg["char_vocab_size"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    raw_toks = ["el", "movie", "كانت", "gamda", "gedan"]
    norm_toks, _ = normalizer.normalize_tokens(raw_toks)
    seq_len = len(raw_toks)
    ids, mask, cids = batch_encode_scratch(
        [norm_toks], word_vocab, max_len=seq_len, char_vocab=char_vocab, max_char_len=cfg.get("max_char_len", 16)
    )
    with torch.no_grad():
        _, attns = model.forward_lid(
            ids.to(device), mask.to(device), char_ids=cids.to(device) if cids is not None else None, return_attns=True
        )
    # Average across heads in the last encoder layer -> [L, L]
    attn_mat = attns[-1][0].mean(dim=0).cpu().numpy()

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(attn_mat, cmap="Blues")
    labels = [f"{r}\n({n})" if r != n else r for r, n in zip(raw_toks, norm_toks)]
    ax.set_xticks(range(seq_len))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticks(range(seq_len))
    ax.set_yticklabels(labels)
    for i in range(seq_len):
        for j in range(seq_len):
            ax.text(j, i, f"{attn_mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.title("Model 1 Self-Attention Map (Last Layer, Head Avg)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model1_attention_heatmap.png", dpi=180)
    plt.close()


def _extract_qualitative_examples(
    records: List[dict],
    lid_preds: List[List[str]],
    normalizer: ArabiziNormalizer,
    n_examples: int = 15,
) -> Dict[str, List[dict]]:
    correct, incorrect = [], []
    for rec, pred in zip(records, lid_preds):
        norm_toks, _ = normalizer.normalize_tokens(rec["tokens"])
        gold = rec["lid_tags"]
        entry = {
            "id": rec["id"],
            "source": rec.get("source", ""),
            "tokens": rec["tokens"],
            "normalized_tokens": norm_toks,
            "gold_tags": gold,
            "pred_tags": pred,
        }
        if pred == gold and len(correct) < n_examples:
            entry["explanation"] = "All tokens matched gold LID tags cleanly across script/dialect boundaries."
            correct.append(entry)
        elif pred != gold and len(incorrect) < n_examples:
            mismatches = [
                f"{t} (gold={g}, pred={p})"
                for t, g, p in zip(rec["tokens"], gold, pred)
                if g != p
            ]
            entry["mismatches"] = mismatches[:5]
            entry["explanation"] = "Confusion near NE/other boundary or dialect/borrowed token ambiguity."
            incorrect.append(entry)
        if len(correct) >= n_examples and len(incorrect) >= n_examples:
            break
    return {"correct": correct, "incorrect": incorrect}


def run_full_evaluation() -> Dict[str, object]:
    """Run Phase 7 error analysis, confusion matrices, OOD evaluation, and qualitative tables."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    normalizer = ArabiziNormalizer.from_lexicon_file(PROCESSED_DIR / "arabizi_lexicon.json")

    lid_train = load_jsonl(PROCESSED_DIR / "lid_train.jsonl")
    lid_test = load_jsonl(PROCESSED_DIR / "lid_test.jsonl")
    self_recs = load_jsonl(SELF_JSONL) if SELF_JSONL.exists() else []
    train_vocab = {t for r in lid_train for t in r["tokens"]}

    report: Dict[str, object] = {"lid_error_breakdown": {}, "ood_self_annotated": {}, "qualitative": {}}

    # Evaluate representative seed=42 checkpoints for Models 1, 2 (XLM-R), 3 (Multitask)
    candidates = [
        ("Model1_Scratch", "scratch", CHECKPOINTS_DIR / "model1_lid_seed42", CHECKPOINTS_DIR / "model1_sentiment_seed42"),
        ("Model2_XLMR", "pretrained", CHECKPOINTS_DIR / "model2_xlmr_lid_seed42", CHECKPOINTS_DIR / "model2_xlmr_sentiment_seed42"),
        ("Model2_MARBERTv2", "pretrained", CHECKPOINTS_DIR / "model2_marbert_lid_seed42", CHECKPOINTS_DIR / "model2_marbert_sentiment_seed42"),
        ("Model3_Multitask", "multitask", CHECKPOINTS_DIR / "model3_fixed_seed42", CHECKPOINTS_DIR / "model3_fixed_seed42"),
    ]

    pred_cache_lid: Dict[str, List[List[str]]] = {}
    for label, kind, lid_ckpt, sent_ckpt in candidates:
        if not (lid_ckpt / "best.pt").exists():
            continue
        if kind == "scratch":
            lid_p, _ = predict_scratch_on_records(lid_ckpt, "lid", lid_test, normalizer)
            plot_scratch_attention_heatmap(lid_ckpt, normalizer)
        elif kind == "pretrained":
            lid_p = predict_pretrained_on_records(lid_ckpt, "lid", lid_test, normalizer)
        else:
            lid_p, _ = predict_multitask_on_records(lid_ckpt, lid_test, normalizer)

        pred_cache_lid[label] = lid_p
        report["lid_error_breakdown"][label] = lid_error_breakdown(lid_test, lid_p, LID_LABELS, train_vocab=train_vocab)
        report["qualitative"][label] = _extract_qualitative_examples(lid_test, lid_p, normalizer, n_examples=15)

        if self_recs:
            if kind == "scratch":
                ood_lid_p, _ = predict_scratch_on_records(lid_ckpt, "lid", self_recs, normalizer)
                ood_sent_p, _ = predict_scratch_on_records(sent_ckpt, "sentiment", self_recs, normalizer)
            elif kind == "pretrained":
                ood_lid_p = predict_pretrained_on_records(lid_ckpt, "lid", self_recs, normalizer)
                ood_sent_p = predict_pretrained_on_records(sent_ckpt, "sentiment", self_recs, normalizer)
            else:
                ood_lid_p, ood_sent_p = predict_multitask_on_records(lid_ckpt, self_recs, normalizer)

            report["ood_self_annotated"][label] = {
                "lid": compute_lid_metrics([r["lid_tags"] for r in self_recs], ood_lid_p, LID_LABELS),
                "sentiment": compute_sentiment_metrics([r["sentiment_id"] for r in self_recs], ood_sent_p, SENT_LABELS),
                "qualitative_ood": _extract_qualitative_examples(self_recs, ood_lid_p, normalizer, n_examples=5),
            }

    # Paired bootstrap comparison on LID test tokens (Model 2 XLM-R vs Model 1, Model 3 vs Model 2 XLM-R)
    flat_gold = [t for r in lid_test for t in r["lid_tags"]]
    bootstrap = {}
    if "Model1_Scratch" in pred_cache_lid and "Model2_XLMR" in pred_cache_lid:
        bootstrap["XLMR_vs_Scratch_LID"] = paired_bootstrap_test(
            flat_gold,
            [p for s in pred_cache_lid["Model1_Scratch"] for p in s],
            [p for s in pred_cache_lid["Model2_XLMR"] for p in s],
            LID_LABELS,
        )
    if "Model2_XLMR" in pred_cache_lid and "Model3_Multitask" in pred_cache_lid:
        bootstrap["Multitask_vs_XLMR_LID"] = paired_bootstrap_test(
            flat_gold,
            [p for s in pred_cache_lid["Model2_XLMR"] for p in s],
            [p for s in pred_cache_lid["Model3_Multitask"] for p in s],
            LID_LABELS,
        )
    report["paired_bootstrap"] = bootstrap

    # Plot error breakdown across models (switch boundary vs monolingual & script)
    if report["lid_error_breakdown"]:
        keys = [
            "boundary:switch_boundary",
            "boundary:monolingual_span",
            "script:arabic",
            "script:latin",
            "raw_tag:MSA(lang1)",
            "raw_tag:Egyptian(lang2)",
        ]
        fig, ax = plt.subplots(figsize=(11, 4.8))
        models = list(report["lid_error_breakdown"].keys())
        x = np.arange(len(keys))
        w = 0.8 / max(1, len(models))
        for i, m in enumerate(models):
            vals = [report["lid_error_breakdown"][m].get(k, {}).get("macro_f1", 0.0) for k in keys]
            ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, width=w, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels([k.split(":", 1)[1] for k in keys], rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Token Macro-F1")
        ax.set_title("LID Performance Breakdown by Switch Boundary, Script, and Dialect")
        ax.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "error_breakdown_lid.png", dpi=180)
        plt.close()

    (RESULTS_DIR / "full_error_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[full eval complete] Saved results/full_error_analysis.json")
    return report


if __name__ == "__main__":
    run_full_evaluation()
