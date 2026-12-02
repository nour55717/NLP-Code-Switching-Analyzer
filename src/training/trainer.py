"""Unified training, profiling, early-stopping, and multi-seed aggregation engine."""

from __future__ import annotations

import csv
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import Adafactor, AutoTokenizer

from src.data.datasets import (
    LID_ID2LABEL,
    LID_LABEL2ID,
    LID_LABELS,
    PROCESSED_DIR,
    SENT_LABELS,
    load_jsonl,
)
from src.evaluation.metrics import compute_lid_metrics, compute_sentiment_metrics
from src.models.finetune_encoder import (
    PretrainedTaskModel,
    align_word_labels_to_subwords,
    decode_subword_preds_to_words,
)
from src.models.multitask import MultitaskEncoderModel
from src.models.scratch_transformer import ScratchTransformerModel
from src.normalization.arabizi import ArabiziNormalizer
from src.preprocessing.cleaner import PreprocessConfig, preprocess_tokens
from src.tokenization.word_char import CharVocab, WordVocab, batch_encode_scratch
from src.utils.seed import set_seed

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def compute_class_weights(label_ids: List[int], num_classes: int) -> torch.Tensor:
    """Inverse-square-root smoothed class weights computed strictly from training labels."""
    counts = np.bincount(np.array(label_ids, dtype=np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = np.sqrt(counts.sum() / (num_classes * counts))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def make_linear_warmup_scheduler(optimizer: torch.optim.Optimizer, num_warmup: int, num_total: int):
    def lr_lambda(step: int) -> float:
        if step < num_warmup:
            return float(step + 1) / float(max(1, num_warmup))
        progress = float(step - num_warmup) / float(max(1, num_total - num_warmup))
        return max(0.0, 1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def prepare_tokens(
    records: List[dict],
    use_franco_normalization: bool = True,
    normalizer: Optional[ArabiziNormalizer] = None,
    prep_cfg: Optional[PreprocessConfig] = None,
) -> List[List[str]]:
    prep_cfg = prep_cfg or PreprocessConfig()
    out: List[List[str]] = []
    for r in records:
        toks = preprocess_tokens(r["tokens"], prep_cfg)
        if use_franco_normalization and normalizer is not None:
            toks, _ = normalizer.normalize_tokens(toks)
        out.append(toks)
    return out


class RecordDataset(Dataset):
    """Lightweight dataset holding tokenized records and gold labels."""

    def __init__(self, records: List[dict], token_seqs: List[List[str]], task: str) -> None:
        self.records = records
        self.token_seqs = token_seqs
        self.task = task

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        item = {
            "id": rec["id"],
            "tokens": self.token_seqs[idx],
            "raw_tokens": rec["tokens"],
        }
        if self.task == "lid":
            item["labels"] = [LID_LABEL2ID[t] for t in rec["lid_tags"]]
        else:
            item["label"] = int(rec["sentiment_id"])
        return item


def _save_epoch_log(history: List[dict], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def _plot_loss_curve(history: List[dict], title: str, fig_path: Path) -> None:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    dv_loss = [h["dev_loss"] for h in history]
    dv_f1 = [h["dev_macro_f1"] for h in history]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.2))
    ax1.plot(epochs, tr_loss, marker="o", label="Train Loss", color="#2E86AB")
    ax1.plot(epochs, dv_loss, marker="s", label="Dev Loss", color="#C73E1D")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(epochs, dv_f1, marker="^", linestyle="--", label="Dev Macro-F1", color="#3B7A57")
    ax2.set_ylabel("Dev Macro-F1")
    ax2.legend(loc="upper right")

    plt.title(title)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=160)
    plt.close()


# ---------------------------------------------------------------------------
# Model 1 Trainer (From-Scratch Transformer)
# ---------------------------------------------------------------------------

def train_and_eval_scratch(
    task: str,
    seed: int = 42,
    run_name: str = "model1",
    d_model: int = 192,
    n_heads: int = 6,
    n_layers: int = 3,
    d_ff: int = 512,
    dropout: float = 0.2,
    norm_first: bool = True,
    pos_encoding: str = "sinusoidal",
    use_franco_normalization: bool = True,
    use_char_features: bool = True,
    max_len: int = 96,
    max_char_len: int = 16,
    min_freq: int = 2,
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    patience: int = 5,
    class_weighted: bool = True,
    limit_train: Optional[int] = None,
    limit_eval: Optional[int] = None,
    eval_test: bool = True,
) -> Dict[str, object]:
    """Train and evaluate Model 1 on either 'lid' or 'sentiment'."""
    set_seed(seed)
    device = get_device()
    normalizer = ArabiziNormalizer.from_lexicon_file(PROCESSED_DIR / "arabizi_lexicon.json")

    split_prefix = "lid" if task == "lid" else "sent"
    tr_recs = load_jsonl(PROCESSED_DIR / f"{split_prefix}_train.jsonl")
    dv_recs = load_jsonl(PROCESSED_DIR / f"{split_prefix}_dev.jsonl")
    te_recs = load_jsonl(PROCESSED_DIR / f"{split_prefix}_test.jsonl")
    if limit_train:
        tr_recs = tr_recs[:limit_train]
    if limit_eval:
        dv_recs = dv_recs[:limit_eval]
        te_recs = te_recs[:limit_eval]

    tr_toks = prepare_tokens(tr_recs, use_franco_normalization, normalizer)
    dv_toks = prepare_tokens(dv_recs, use_franco_normalization, normalizer)
    te_toks = prepare_tokens(te_recs, use_franco_normalization, normalizer)

    word_vocab = WordVocab.build(tr_toks, min_freq=min_freq)
    char_vocab = CharVocab.build(tr_toks, min_freq=2) if use_char_features else None

    tr_ds = RecordDataset(tr_recs, tr_toks, task=task)
    dv_ds = RecordDataset(dv_recs, dv_toks, task=task)
    te_ds = RecordDataset(te_recs, te_toks, task=task)

    def collate_fn(batch: List[dict]) -> dict:
        tok_seqs = [b["tokens"] for b in batch]
        input_ids, attn_mask, char_ids = batch_encode_scratch(
            tok_seqs, word_vocab, max_len=max_len, char_vocab=char_vocab, max_char_len=max_char_len
        )
        out = {"input_ids": input_ids, "attention_mask": attn_mask, "char_ids": char_ids, "tokens": tok_seqs}
        if task == "lid":
            lbl_mat = torch.full((len(batch), max_len), -100, dtype=torch.long)
            raw_lbls = []
            for i, b in enumerate(batch):
                trimmed = b["labels"][:max_len]
                lbl_mat[i, : len(trimmed)] = torch.tensor(trimmed, dtype=torch.long)
                raw_lbls.append(b["labels"])
            out["labels"] = lbl_mat
            out["raw_labels"] = raw_lbls
        else:
            out["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return out

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    dv_loader = DataLoader(dv_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    num_classes = len(LID_LABELS) if task == "lid" else len(SENT_LABELS)
    model = ScratchTransformerModel(
        vocab_size=len(word_vocab),
        num_lid_labels=len(LID_LABELS),
        num_sent_labels=len(SENT_LABELS),
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        dropout=dropout,
        max_len=max_len + 8,
        norm_first=norm_first,
        pos_encoding=pos_encoding,
        use_char_features=use_char_features,
        char_vocab_size=len(char_vocab) if char_vocab is not None else 64,
    ).to(device)

    if class_weighted:
        flat_y = (
            [LID_LABEL2ID[t] for r in tr_recs for t in r["lid_tags"]]
            if task == "lid"
            else [int(r["sentiment_id"]) for r in tr_recs]
        )
        cw = compute_class_weights(flat_y, num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=cw, ignore_index=-100)
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=-100)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(tr_loader))
    scheduler = make_linear_warmup_scheduler(optimizer, int(0.1 * total_steps), total_steps)

    ckpt_dir = CHECKPOINTS_DIR / f"{run_name}_{task}_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    word_vocab.save(ckpt_dir / "word_vocab.json")
    if char_vocab is not None:
        char_vocab.save(ckpt_dir / "char_vocab.json")

    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history: List[dict] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    def eval_loader(loader: DataLoader) -> Tuple[float, dict, list, list]:
        model.eval()
        total_loss = 0.0
        n_batches = 0
        all_preds, all_golds = [], []
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                cids = batch["char_ids"].to(device) if batch["char_ids"] is not None else None
                lbls = batch["labels"].to(device)
                if task == "lid":
                    logits = model.forward_lid(ids, mask, char_ids=cids)
                    loss = criterion(logits.view(-1, num_classes), lbls.view(-1))
                    preds = logits.argmax(dim=-1).cpu().tolist()
                    for i, raw_l in enumerate(batch["raw_labels"]):
                        n_tok = len(raw_l)
                        p_seq = [LID_ID2LABEL[p] for p in preds[i][: min(n_tok, max_len)]]
                        if len(p_seq) < n_tok:
                            p_seq.extend(["OTHER_NE"] * (n_tok - len(p_seq)))
                        all_preds.append(p_seq)
                        all_golds.append([LID_ID2LABEL[x] for x in raw_l])
                else:
                    logits = model.forward_sentiment(ids, mask, char_ids=cids)
                    loss = criterion(logits, lbls)
                    all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                    all_golds.extend(lbls.cpu().tolist())
                total_loss += float(loss.item())
                n_batches += 1

        avg_loss = total_loss / max(1, n_batches)
        if task == "lid":
            metrics = compute_lid_metrics(all_golds, all_preds, LID_LABELS)
        else:
            metrics = compute_sentiment_metrics(all_golds, all_preds, SENT_LABELS)
        return avg_loss, metrics, all_golds, all_preds

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for batch in tr_loader:
            optimizer.zero_grad()
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            cids = batch["char_ids"].to(device) if batch["char_ids"] is not None else None
            lbls = batch["labels"].to(device)

            if task == "lid":
                logits = model.forward_lid(ids, mask, char_ids=cids)
                loss = criterion(logits.view(-1, num_classes), lbls.view(-1))
            else:
                logits = model.forward_sentiment(ids, mask, char_ids=cids)
                loss = criterion(logits, lbls)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss_sum += float(loss.item())

        tr_loss = tr_loss_sum / max(1, len(tr_loader))
        dv_loss, dv_metrics, _, _ = eval_loader(dv_loader)
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "dev_loss": dv_loss,
                "dev_macro_f1": dv_metrics["macro_f1"],
                "dev_accuracy": dv_metrics["accuracy"],
            }
        )
        if dv_metrics["macro_f1"] > best_f1:
            best_f1 = float(dv_metrics["macro_f1"])
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "vocab_size": len(word_vocab),
                        "d_model": d_model,
                        "n_heads": n_heads,
                        "n_layers": n_layers,
                        "d_ff": d_ff,
                        "dropout": dropout,
                        "max_len": max_len + 8,
                        "norm_first": norm_first,
                        "pos_encoding": pos_encoding,
                        "use_char_features": use_char_features,
                        "char_vocab_size": len(char_vocab) if char_vocab is not None else 64,
                        "use_franco_normalization": use_franco_normalization,
                        "max_char_len": max_char_len,
                    },
                },
                ckpt_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    train_wall_sec = time.perf_counter() - t0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    )

    # Load best checkpoint and evaluate dev + test + latency
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])

    t_inf0 = time.perf_counter()
    dv_loss, dv_metrics, dv_golds, dv_preds = eval_loader(dv_loader)
    inf_sec = time.perf_counter() - t_inf0

    test_metrics = {}
    te_golds, te_preds = [], []
    if eval_test:
        _, test_metrics, te_golds, te_preds = eval_loader(te_loader)

    _save_epoch_log(history, RESULTS_DIR / f"{run_name}_{task}_seed{seed}_history.csv")
    _plot_loss_curve(
        history,
        f"{run_name} ({task.upper()}, seed={seed})",
        FIGURES_DIR / f"loss_{run_name}_{task}_seed{seed}.png",
    )

    result = {
        "run_name": run_name,
        "model_family": "scratch_transformer",
        "task": task,
        "seed": seed,
        "device": str(device),
        "params": count_parameters(model),
        "hyperparameters": {
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "dropout": dropout,
            "norm_first": norm_first,
            "pos_encoding": pos_encoding,
            "use_franco_normalization": use_franco_normalization,
            "use_char_features": use_char_features,
            "lr": lr,
            "batch_size": batch_size,
        },
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "train_wall_sec": float(train_wall_sec),
        "peak_vram_mb": float(peak_mem_mb),
        "dev_inference_ms_per_sample": 1000.0 * inf_sec / max(1, len(dv_recs)),
        "dev_metrics": dv_metrics,
        "test_metrics": test_metrics,
        "checkpoint_dir": str(ckpt_dir),
    }
    (RESULTS_DIR / f"{run_name}_{task}_seed{seed}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if eval_test:
        (RESULTS_DIR / f"{run_name}_{task}_seed{seed}_preds.json").write_text(
            json.dumps({"golds": te_golds, "preds": te_preds}, ensure_ascii=False), encoding="utf-8"
        )
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Model 2 Trainer (Fine-Tuned Pretrained Encoder)
# ---------------------------------------------------------------------------

def train_and_eval_pretrained(
    model_name: str,
    task: str,
    seed: int = 42,
    run_name: str = "model2_xlmr",
    use_franco_normalization: bool = True,
    max_len: int = 96,
    epochs: int = 5,
    batch_size: int = 16,
    grad_accum_steps: int = 1,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    dropout: float = 0.1,
    patience: int = 2,
    fp16: bool = True,
    class_weighted: bool = True,
    limit_train: Optional[int] = None,
    limit_eval: Optional[int] = None,
    eval_test: bool = True,
) -> Dict[str, object]:
    """Fine-tune a Hugging Face encoder (XLM-R, MARBERTv2, mBERT) for LID or sentiment."""
    set_seed(seed)
    device = get_device()
    use_bf16 = fp16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_amp = fp16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    normalizer = ArabiziNormalizer.from_lexicon_file(PROCESSED_DIR / "arabizi_lexicon.json")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    split_prefix = "lid" if task == "lid" else "sent"
    tr_recs = load_jsonl(PROCESSED_DIR / f"{split_prefix}_train.jsonl")
    dv_recs = load_jsonl(PROCESSED_DIR / f"{split_prefix}_dev.jsonl")
    te_recs = load_jsonl(PROCESSED_DIR / f"{split_prefix}_test.jsonl")
    if limit_train:
        tr_recs = tr_recs[:limit_train]
    if limit_eval:
        dv_recs = dv_recs[:limit_eval]
        te_recs = te_recs[:limit_eval]

    tr_toks = prepare_tokens(tr_recs, use_franco_normalization, normalizer)
    dv_toks = prepare_tokens(dv_recs, use_franco_normalization, normalizer)
    te_toks = prepare_tokens(te_recs, use_franco_normalization, normalizer)

    tr_ds = RecordDataset(tr_recs, tr_toks, task=task)
    dv_ds = RecordDataset(dv_recs, dv_toks, task=task)
    te_ds = RecordDataset(te_recs, te_toks, task=task)

    def collate_fn(batch: List[dict]) -> dict:
        tok_seqs = [b["tokens"] for b in batch]
        enc = tokenizer(
            tok_seqs,
            is_split_into_words=True,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        out = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "word_ids_list": [enc.word_ids(batch_index=i) for i in range(len(batch))],
        }
        if task == "lid":
            raw_lbls = [b["labels"] for b in batch]
            out["labels"] = align_word_labels_to_subwords(enc, raw_lbls, ignore_index=-100)
            out["raw_labels"] = raw_lbls
        else:
            out["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return out

    low_vram = (
        torch.cuda.is_available()
        and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) <= 6.0
    )

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    dv_loader = DataLoader(dv_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_fn)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_fn)

    num_classes = len(LID_LABELS) if task == "lid" else len(SENT_LABELS)
    model = PretrainedTaskModel(
        model_name=model_name,
        task=task,
        num_labels=num_classes,
        dropout=dropout,
        freeze_embeddings=low_vram,
    ).to(device)

    if class_weighted:
        flat_y = (
            [LID_LABEL2ID[t] for r in tr_recs for t in r["lid_tags"]]
            if task == "lid"
            else [int(r["sentiment_id"]) for r in tr_recs]
        )
        cw = compute_class_weights(flat_y, num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=cw, ignore_index=-100)
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=-100)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if low_vram:
        # Adafactor uses factored second moments (no 2x fp32 Adam buffers), keeping XLM-R < 2 GB VRAM
        optimizer = Adafactor(
            trainable_params,
            lr=lr,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(tr_loader) / grad_accum_steps))
    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = make_linear_warmup_scheduler(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    ckpt_dir = CHECKPOINTS_DIR / f"{run_name}_{task}_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history: List[dict] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    def eval_loader(loader: DataLoader) -> Tuple[float, dict, list, list]:
        model.eval()
        total_loss = 0.0
        n_batches = 0
        all_preds, all_golds = [], []
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                lbls = batch["labels"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    logits = model(ids, mask)
                    if task == "lid":
                        loss = criterion(logits.view(-1, num_classes), lbls.view(-1))
                    else:
                        loss = criterion(logits, lbls)
                total_loss += float(loss.item())
                n_batches += 1

                if task == "lid":
                    sub_preds = logits.argmax(dim=-1).cpu().tolist()
                    for i, raw_l in enumerate(batch["raw_labels"]):
                        word_p = decode_subword_preds_to_words(
                            sub_preds[i], batch["word_ids_list"][i], len(raw_l), fallback_id=0
                        )
                        all_preds.append([LID_ID2LABEL[p] for p in word_p])
                        all_golds.append([LID_ID2LABEL[x] for x in raw_l])
                else:
                    all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                    all_golds.extend(lbls.cpu().tolist())

        avg_loss = total_loss / max(1, n_batches)
        metrics = (
            compute_lid_metrics(all_golds, all_preds, LID_LABELS)
            if task == "lid"
            else compute_sentiment_metrics(all_golds, all_preds, SENT_LABELS)
        )
        return avg_loss, metrics, all_golds, all_preds

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(tr_loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbls = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(ids, mask)
                loss = (
                    criterion(logits.view(-1, num_classes), lbls.view(-1))
                    if task == "lid"
                    else criterion(logits, lbls)
                )
                loss_scaled = loss / grad_accum_steps

            scaler.scale(loss_scaled).backward()
            tr_loss_sum += float(loss.item())

            if step % grad_accum_steps == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, foreach=not low_vram)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        tr_loss = tr_loss_sum / max(1, len(tr_loader))
        dv_loss, dv_metrics, _, _ = eval_loader(dv_loader)
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "dev_loss": dv_loss,
                "dev_macro_f1": dv_metrics["macro_f1"],
                "dev_accuracy": dv_metrics["accuracy"],
            }
        )
        if dv_metrics["macro_f1"] > best_f1:
            best_f1 = float(dv_metrics["macro_f1"])
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_name": model_name,
                    "task": task,
                    "use_franco_normalization": use_franco_normalization,
                    "max_len": max_len,
                },
                ckpt_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    train_wall_sec = time.perf_counter() - t0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    )

    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])

    t_inf0 = time.perf_counter()
    dv_loss, dv_metrics, dv_golds, dv_preds = eval_loader(dv_loader)
    inf_sec = time.perf_counter() - t_inf0

    test_metrics = {}
    te_golds, te_preds = [], []
    if eval_test:
        _, test_metrics, te_golds, te_preds = eval_loader(te_loader)

    _save_epoch_log(history, RESULTS_DIR / f"{run_name}_{task}_seed{seed}_history.csv")
    _plot_loss_curve(
        history,
        f"{run_name} ({task.upper()}, seed={seed})",
        FIGURES_DIR / f"loss_{run_name}_{task}_seed{seed}.png",
    )

    result = {
        "run_name": run_name,
        "model_family": "pretrained_encoder",
        "backbone": model_name,
        "task": task,
        "seed": seed,
        "device": str(device),
        "params": count_parameters(model),
        "hyperparameters": {
            "model_name": model_name,
            "lr": lr,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "dropout": dropout,
            "max_len": max_len,
            "use_franco_normalization": use_franco_normalization,
            "fp16": use_amp,
        },
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "train_wall_sec": float(train_wall_sec),
        "peak_vram_mb": float(peak_mem_mb),
        "dev_inference_ms_per_sample": 1000.0 * inf_sec / max(1, len(dv_recs)),
        "dev_metrics": dv_metrics,
        "test_metrics": test_metrics,
        "checkpoint_dir": str(ckpt_dir),
    }
    (RESULTS_DIR / f"{run_name}_{task}_seed{seed}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if eval_test:
        (RESULTS_DIR / f"{run_name}_{task}_seed{seed}_preds.json").write_text(
            json.dumps({"golds": te_golds, "preds": te_preds}, ensure_ascii=False), encoding="utf-8"
        )
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Model 3 Trainer (Shared-Encoder Multitask)
# ---------------------------------------------------------------------------

def train_and_eval_multitask(
    model_name: str = "xlm-roberta-base",
    seed: int = 42,
    run_name: str = "model3_multitask",
    loss_weighting: str = "fixed",
    lambda_lid: float = 1.0,
    lambda_sent: float = 1.0,
    sampling_strategy: str = "proportional",
    use_franco_normalization: bool = True,
    max_len: int = 96,
    epochs: int = 4,
    batch_size: int = 16,
    grad_accum_steps: int = 1,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    dropout: float = 0.15,
    patience: int = 2,
    fp16: bool = True,
    limit_sent_train: Optional[int] = None,
    eval_test: bool = True,
) -> Dict[str, object]:
    """Train Model 3 jointly on LID and Sentiment using alternating/proportional batching."""
    set_seed(seed)
    device = get_device()
    use_bf16 = fp16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_amp = fp16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    normalizer = ArabiziNormalizer.from_lexicon_file(PROCESSED_DIR / "arabizi_lexicon.json")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    lid_tr = load_jsonl(PROCESSED_DIR / "lid_train.jsonl")
    lid_dv = load_jsonl(PROCESSED_DIR / "lid_dev.jsonl")
    lid_te = load_jsonl(PROCESSED_DIR / "lid_test.jsonl")
    sent_tr = load_jsonl(PROCESSED_DIR / "sent_train.jsonl")
    if limit_sent_train:
        sent_tr = sent_tr[:limit_sent_train]
    sent_dv = load_jsonl(PROCESSED_DIR / "sent_dev.jsonl")
    sent_te = load_jsonl(PROCESSED_DIR / "sent_test.jsonl")

    lid_tr_ds = RecordDataset(lid_tr, prepare_tokens(lid_tr, use_franco_normalization, normalizer), "lid")
    lid_dv_ds = RecordDataset(lid_dv, prepare_tokens(lid_dv, use_franco_normalization, normalizer), "lid")
    lid_te_ds = RecordDataset(lid_te, prepare_tokens(lid_te, use_franco_normalization, normalizer), "lid")

    sent_tr_ds = RecordDataset(sent_tr, prepare_tokens(sent_tr, use_franco_normalization, normalizer), "sentiment")
    sent_dv_ds = RecordDataset(sent_dv, prepare_tokens(sent_dv, use_franco_normalization, normalizer), "sentiment")
    sent_te_ds = RecordDataset(sent_te, prepare_tokens(sent_te, use_franco_normalization, normalizer), "sentiment")

    def collate_lid(batch: List[dict]) -> dict:
        tok_seqs = [b["tokens"] for b in batch]
        enc = tokenizer(tok_seqs, is_split_into_words=True, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        raw_lbls = [b["labels"] for b in batch]
        return {
            "task": "lid",
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "word_ids_list": [enc.word_ids(batch_index=i) for i in range(len(batch))],
            "labels": align_word_labels_to_subwords(enc, raw_lbls, ignore_index=-100),
            "raw_labels": raw_lbls,
        }

    def collate_sent(batch: List[dict]) -> dict:
        tok_seqs = [b["tokens"] for b in batch]
        enc = tokenizer(tok_seqs, is_split_into_words=True, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return {
            "task": "sentiment",
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        }

    low_vram = (
        torch.cuda.is_available()
        and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) <= 6.0
    )

    lid_tr_loader = DataLoader(lid_tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_lid)
    lid_dv_loader = DataLoader(lid_dv_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_lid)
    lid_te_loader = DataLoader(lid_te_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_lid)

    sent_tr_loader = DataLoader(sent_tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sent)
    sent_dv_loader = DataLoader(sent_dv_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_sent)
    sent_te_loader = DataLoader(sent_te_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_sent)

    model = MultitaskEncoderModel(
        model_name=model_name,
        num_lid_labels=len(LID_LABELS),
        num_sent_labels=len(SENT_LABELS),
        dropout=dropout,
        loss_weighting=loss_weighting,
        lambda_lid=lambda_lid,
        lambda_sent=lambda_sent,
        freeze_embeddings=low_vram,
    ).to(device)

    cw_lid = compute_class_weights([LID_LABEL2ID[t] for r in lid_tr for t in r["lid_tags"]], len(LID_LABELS)).to(device)
    cw_sent = compute_class_weights([int(r["sentiment_id"]) for r in sent_tr], len(SENT_LABELS)).to(device)
    crit_lid = nn.CrossEntropyLoss(weight=cw_lid, ignore_index=-100)
    crit_sent = nn.CrossEntropyLoss(weight=cw_sent)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if low_vram:
        # Adafactor uses factored second moments (no 2x fp32 Adam buffers), keeping XLM-R < 2 GB VRAM
        optimizer = Adafactor(
            trainable_params,
            lr=lr,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    # Build task schedule per epoch
    n_lid_batches = len(lid_tr_loader)
    n_sent_batches = len(sent_tr_loader)
    if sampling_strategy == "alternating":
        epoch_batches = 2 * max(n_lid_batches, n_sent_batches)
    else:  # proportional
        epoch_batches = n_lid_batches + n_sent_batches
    total_steps = max(1, epochs * math.ceil(epoch_batches / grad_accum_steps))
    scheduler = make_linear_warmup_scheduler(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    ckpt_dir = CHECKPOINTS_DIR / f"{run_name}_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_avg_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history: List[dict] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    def eval_both(l_loader: DataLoader, s_loader: DataLoader) -> Tuple[float, dict, dict, list, list, list, list]:
        model.eval()
        l_preds, l_golds, s_preds, s_golds = [], [], [], []
        loss_sum, cnt = 0.0, 0
        with torch.no_grad():
            for batch in l_loader:
                ids, mask, lbls = batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["labels"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    logits = model.forward_lid(ids, mask)
                    loss_sum += float(crit_lid(logits.view(-1, len(LID_LABELS)), lbls.view(-1)).item())
                cnt += 1
                sub_p = logits.argmax(dim=-1).cpu().tolist()
                for i, raw_l in enumerate(batch["raw_labels"]):
                    wp = decode_subword_preds_to_words(sub_p[i], batch["word_ids_list"][i], len(raw_l), 0)
                    l_preds.append([LID_ID2LABEL[p] for p in wp])
                    l_golds.append([LID_ID2LABEL[x] for x in raw_l])

            for batch in s_loader:
                ids, mask, lbls = batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["labels"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    logits = model.forward_sentiment(ids, mask)
                    loss_sum += float(crit_sent(logits, lbls).item())
                cnt += 1
                s_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                s_golds.extend(lbls.cpu().tolist())

        m_lid = compute_lid_metrics(l_golds, l_preds, LID_LABELS)
        m_sent = compute_sentiment_metrics(s_golds, s_preds, SENT_LABELS)
        return loss_sum / max(1, cnt), m_lid, m_sent, l_golds, l_preds, s_golds, s_preds

    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        lid_iter = iter(lid_tr_loader)
        sent_iter = iter(sent_tr_loader)

        if sampling_strategy == "alternating":
            schedule = ["lid", "sentiment"] * max(n_lid_batches, n_sent_batches)
        else:
            schedule = ["lid"] * n_lid_batches + ["sentiment"] * n_sent_batches
            rng.shuffle(schedule)

        tr_loss_sum = 0.0
        optimizer.zero_grad()
        for step, t_name in enumerate(schedule, start=1):
            if t_name == "lid":
                try:
                    batch = next(lid_iter)
                except StopIteration:
                    lid_iter = iter(lid_tr_loader)
                    batch = next(lid_iter)
            else:
                try:
                    batch = next(sent_iter)
                except StopIteration:
                    sent_iter = iter(sent_tr_loader)
                    batch = next(sent_iter)

            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbls = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                if t_name == "lid":
                    logits = model.forward_lid(ids, mask)
                    raw_loss = crit_lid(logits.view(-1, len(LID_LABELS)), lbls.view(-1))
                else:
                    logits = model.forward_sentiment(ids, mask)
                    raw_loss = crit_sent(logits, lbls)
                loss = model.scale_task_loss(t_name, raw_loss)
                loss_scaled = loss / grad_accum_steps

            scaler.scale(loss_scaled).backward()
            tr_loss_sum += float(raw_loss.item())

            if step % grad_accum_steps == 0 or step == len(schedule):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, foreach=not low_vram)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        dv_loss, m_lid, m_sent, _, _, _, _ = eval_both(lid_dv_loader, sent_dv_loader)
        avg_f1 = 0.5 * (m_lid["macro_f1"] + m_sent["macro_f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss_sum / max(1, len(schedule)),
                "dev_loss": dv_loss,
                "dev_macro_f1": avg_f1,
                "dev_lid_f1": m_lid["macro_f1"],
                "dev_sent_f1": m_sent["macro_f1"],
            }
        )
        if avg_f1 > best_avg_f1:
            best_avg_f1 = avg_f1
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_name": model_name,
                    "loss_weighting": loss_weighting,
                    "use_franco_normalization": use_franco_normalization,
                    "max_len": max_len,
                },
                ckpt_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    train_wall_sec = time.perf_counter() - t0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    )

    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])

    t_inf0 = time.perf_counter()
    _, dv_lid, dv_sent, _, _, _, _ = eval_both(lid_dv_loader, sent_dv_loader)
    inf_sec = time.perf_counter() - t_inf0

    te_lid, te_sent = {}, {}
    te_lg, te_lp, te_sg, te_sp = [], [], [], []
    if eval_test:
        _, te_lid, te_sent, te_lg, te_lp, te_sg, te_sp = eval_both(lid_te_loader, sent_te_loader)

    _save_epoch_log(history, RESULTS_DIR / f"{run_name}_seed{seed}_history.csv")
    _plot_loss_curve(history, f"{run_name} (seed={seed})", FIGURES_DIR / f"loss_{run_name}_seed{seed}.png")

    result = {
        "run_name": run_name,
        "model_family": "multitask_encoder",
        "backbone": model_name,
        "seed": seed,
        "device": str(device),
        "params": count_parameters(model),
        "hyperparameters": {
            "model_name": model_name,
            "loss_weighting": loss_weighting,
            "lambda_lid": lambda_lid,
            "lambda_sent": lambda_sent,
            "sampling_strategy": sampling_strategy,
            "lr": lr,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "dropout": dropout,
            "use_franco_normalization": use_franco_normalization,
        },
        "learned_task_weights": model.get_learned_weights(),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "train_wall_sec": float(train_wall_sec),
        "peak_vram_mb": float(peak_mem_mb),
        "dev_inference_ms_per_sample": 1000.0 * inf_sec / max(1, len(lid_dv) + len(sent_dv)),
        "dev_lid_metrics": dv_lid,
        "dev_sent_metrics": dv_sent,
        "test_lid_metrics": te_lid,
        "test_sent_metrics": te_sent,
        "checkpoint_dir": str(ckpt_dir),
    }
    (RESULTS_DIR / f"{run_name}_seed{seed}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if eval_test:
        (RESULTS_DIR / f"{run_name}_seed{seed}_preds.json").write_text(
            json.dumps(
                {"lid_golds": te_lg, "lid_preds": te_lp, "sent_golds": te_sg, "sent_preds": te_sp},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    del model, optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
