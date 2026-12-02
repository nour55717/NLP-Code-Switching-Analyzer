"""Model 2: Fine-tuned pretrained multilingual/Arabic encoders (XLM-R, MARBERTv2, mBERT).

Includes exact word-to-subword label alignment (labeling the first subword of
each word and assigning -100 to continuation subwords & special tokens) and
decoding back to word-level predictions for exact comparison with Model 1.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


def align_word_labels_to_subwords(
    tokenized_batch,
    word_labels_batch: List[List[int]],
    ignore_index: int = -100,
) -> torch.Tensor:
    """Align word-level LID labels to subword tokens using ``word_ids()``.

    Rule (Rubric 4.3):
        - Special tokens (word_id is None) -> ``ignore_index`` (-100)
        - First subword of each word       -> word's gold label id
        - Continuation subwords            -> ``ignore_index`` (-100)
    """
    aligned: List[List[int]] = []
    for batch_idx, word_labels in enumerate(word_labels_batch):
        word_ids = tokenized_batch.word_ids(batch_index=batch_idx)
        prev_word_id: Optional[int] = None
        row_labels: List[int] = []
        for wid in word_ids:
            if wid is None or wid >= len(word_labels):
                row_labels.append(ignore_index)
            elif wid != prev_word_id:
                row_labels.append(int(word_labels[wid]))
            else:
                row_labels.append(ignore_index)
            prev_word_id = wid
        aligned.append(row_labels)
    return torch.tensor(aligned, dtype=torch.long)


def decode_subword_preds_to_words(
    pred_ids: List[int],
    word_ids: List[Optional[int]],
    num_words: int,
    fallback_id: int = 0,
) -> List[int]:
    """Map subword-level predictions back to exact word-level predictions (length == num_words)."""
    word_preds: List[Optional[int]] = [None] * num_words
    prev_wid: Optional[int] = None
    for sub_pred, wid in zip(pred_ids, word_ids):
        if wid is None or wid >= num_words:
            prev_wid = wid
            continue
        if wid != prev_wid and word_preds[wid] is None:
            word_preds[wid] = int(sub_pred)
        prev_wid = wid
    return [p if p is not None else fallback_id for p in word_preds]


class PretrainedTaskModel(nn.Module):
    """Single-task fine-tuned encoder for either token-level LID or sentence sentiment."""

    def __init__(
        self,
        model_name: str,
        task: str,
        num_labels: int = 3,
        dropout: float = 0.1,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        if task not in {"lid", "sentiment"}:
            raise ValueError(f"task must be 'lid' or 'sentiment', got {task}")
        self.model_name = model_name
        self.task = task
        self.freeze_embeddings = freeze_embeddings
        self.config = AutoConfig.from_pretrained(model_name)
        try:
            self.encoder = AutoModel.from_pretrained(
                model_name, config=self.config, use_kernels=False, low_cpu_mem_usage=True
            )
        except TypeError:
            self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        if freeze_embeddings and hasattr(self.encoder, "embeddings"):
            for p in self.encoder.embeddings.parameters():
                p.requires_grad = False
            self.encoder.embeddings.half()
        hidden_size = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass returning [B, L, C] for LID or [B, C] for sentiment."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = outputs.last_hidden_state  # [B, L, H]

        if self.task == "lid":
            return self.classifier(self.dropout(seq_out))

        # Mean pooling over non-padding tokens is more robust across XLM-R/mBERT/MARBERT
        # than relying solely on <s> / [CLS] on code-switched short tweets.
        mask_f = attention_mask.unsqueeze(-1).float()
        pooled = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return self.classifier(self.dropout(pooled))
