"""Model 3: Shared-encoder multitask architecture for joint LID + Sentiment.

Supports:
1. Pretrained Hugging Face shared backbone (XLM-R / MARBERTv2) OR from-scratch encoder.
2. Two task heads:
   - Token-level LID head [B, L, num_lid_labels]
   - Sentence-level Sentiment head [B, num_sent_labels]
3. Two loss-weighting strategies:
   - Fixed linear combination: L = lambda_lid * L_lid + lambda_sent * L_sent
   - Learned homoscedastic uncertainty weighting (Kendall et al., 2018):
     L = 0.5 * exp(-s_lid) * L_lid + 0.5 * s_lid + 0.5 * exp(-s_sent) * L_sent + 0.5 * s_sent
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class MultitaskEncoderModel(nn.Module):
    """Shared multilingual/Arabic encoder with joint LID and Sentiment heads."""

    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        num_lid_labels: int = 3,
        num_sent_labels: int = 3,
        dropout: float = 0.15,
        loss_weighting: str = "fixed",
        lambda_lid: float = 1.0,
        lambda_sent: float = 1.0,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.loss_weighting = loss_weighting
        self.lambda_lid = lambda_lid
        self.lambda_sent = lambda_sent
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
        self.lid_head = nn.Linear(hidden_size, num_lid_labels)
        self.sent_head = nn.Linear(hidden_size, num_sent_labels)

        if loss_weighting == "uncertainty":
            # Log-variance parameters s_i = log(sigma_i^2), initialized at 0 (weight = 0.5)
            self.log_var_lid = nn.Parameter(torch.zeros(1))
            self.log_var_sent = nn.Parameter(torch.zeros(1))
        else:
            self.log_var_lid = None
            self.log_var_sent = None

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state  # [B, L, H]

    def forward_lid(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seq_out = self.encode(input_ids, attention_mask)
        return self.lid_head(self.dropout(seq_out))

    def forward_sentiment(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seq_out = self.encode(input_ids, attention_mask)
        mask_f = attention_mask.unsqueeze(-1).float()
        pooled = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return self.sent_head(self.dropout(pooled))

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run both heads in one shared pass (used for joint evaluation/inference)."""
        seq_out = self.encode(input_ids, attention_mask)
        dropped = self.dropout(seq_out)
        lid_logits = self.lid_head(dropped)
        mask_f = attention_mask.unsqueeze(-1).float()
        pooled = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        sent_logits = self.sent_head(self.dropout(pooled))
        return lid_logits, sent_logits

    def scale_task_loss(self, task: str, raw_loss: torch.Tensor) -> torch.Tensor:
        """Apply fixed or uncertainty-based weighting to a single-task batch loss."""
        if self.loss_weighting == "uncertainty":
            log_var = self.log_var_lid if task == "lid" else self.log_var_sent
            assert log_var is not None
            precision = torch.exp(-log_var)
            return 0.5 * precision * raw_loss + 0.5 * log_var
        weight = self.lambda_lid if task == "lid" else self.lambda_sent
        return weight * raw_loss

    def get_learned_weights(self) -> Dict[str, float]:
        """Inspect effective task weights for logging/analysis."""
        if self.loss_weighting == "uncertainty" and self.log_var_lid is not None and self.log_var_sent is not None:
            return {
                "eff_weight_lid": float(0.5 * torch.exp(-self.log_var_lid).item()),
                "eff_weight_sent": float(0.5 * torch.exp(-self.log_var_sent).item()),
                "log_var_lid": float(self.log_var_lid.item()),
                "log_var_sent": float(self.log_var_sent.item()),
            }
        return {"eff_weight_lid": self.lambda_lid, "eff_weight_sent": self.lambda_sent}
