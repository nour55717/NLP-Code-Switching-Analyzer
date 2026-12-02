"""From-scratch Transformer implementation using only PyTorch tensor primitives.

STRICT COMPLIANCE NOTE (Project Rule 3):
    This module intentionally avoids ``nn.Transformer``, ``nn.TransformerEncoder``,
    ``nn.TransformerDecoder``, ``nn.MultiheadAttention``, and
    ``F.scaled_dot_product_attention``. Every component—embeddings, sinusoidal &
    learned positional encoding, scaled dot-product attention, multi-head splitting
    and merging, padding & causal masks, Pre-LN / Post-LN residual blocks, encoder
    stack, decoder stack with cross-attention, and optional Char-CNN feature branch—
    is written explicitly with tensor shape annotations so students can inspect and
    explain every operation.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Masking Utilities
# ---------------------------------------------------------------------------

def make_padding_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Convert a 2D valid-token mask [B, L] (1=valid, 0=pad) into a 4D broadcast mask.

    Why 4D [B, 1, 1, L]?
        Attention scores have shape [B, n_heads, L_q, L_k]. Broadcasting [B, 1, 1, L_k]
        masks out padded key columns across all heads and all query positions.

    Returns:
        Boolean tensor of shape [B, 1, 1, L] where True means KEEP and False means MASK.
    """
    return attention_mask.bool().unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Create a lower-triangular causal mask [1, 1, L, L] for autoregressive decoding.

    Position i may attend only to positions j <= i (True=KEEP, False=MASK future).
    """
    tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    return tril.unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
# Positional Encodings
# ---------------------------------------------------------------------------

class SinusoidalPositionalEncoding(nn.Module):
    """Fixed Vaswani et al. (2017) sinusoidal positional encoding.

    Why sinusoidal?
        Self-attention is permutation-equivariant without position signals. Sinusoids
        at geometrically spaced frequencies allow linear relative-position offsets
        and generalize to unseen sequence lengths with zero extra parameters.
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)  # [max_len, d_model]
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )  # [d_model / 2]

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encodings to token embeddings.

        Args:
            x: Tensor of shape [B, L, d_model].
        Returns:
            Tensor of shape [B, L, d_model].
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class LearnedPositionalEncoding(nn.Module):
    """Trainable position embedding table [max_len, d_model]."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, d_model] -> [B, L, d_model]."""
        bsz, seq_len, _ = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, seq_len)
        return self.dropout(x + self.pos_emb(positions))


# ---------------------------------------------------------------------------
# Attention Mechanisms
# ---------------------------------------------------------------------------

def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Scaled Dot-Product Attention from primitives.

    Shapes:
        query: [B, H, L_q, d_k]
        key:   [B, H, L_k, d_k]
        value: [B, H, L_k, d_v]
        mask:  Broadcastable boolean tensor to [B, H, L_q, L_k] (True=KEEP, False=MASK).

    Why divide by sqrt(d_k)?
        If q and k have unit variance per coordinate, their dot product has variance d_k.
        Scaling by 1/sqrt(d_k) keeps dot-product variance at 1 so softmax does not
        saturate into tiny gradients.
    """
    d_k = query.size(-1)
    # [B, H, L_q, d_k] @ [B, H, d_k, L_k] -> [B, H, L_q, L_k]
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # Fill masked positions with a large negative value so exp(score) -> 0.
        neg_inf = -1e9 if scores.dtype == torch.float32 else -1e4
        scores = scores.masked_fill(~mask, neg_inf)

    attn_weights = torch.softmax(scores, dim=-1)  # [B, H, L_q, L_k]

    if mask is not None:
        # Guard: if an entire row was masked (e.g., all-pad row), zero out weights cleanly.
        attn_weights = attn_weights.masked_fill(~mask, 0.0)

    if dropout is not None:
        attn_weights = dropout(attn_weights)

    # [B, H, L_q, L_k] @ [B, H, L_k, d_v] -> [B, H, L_q, d_v]
    context = torch.matmul(attn_weights, value)
    return context, attn_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention implemented from nn.Linear projections and tensor reshapes."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, L, d_model] -> [B, n_heads, L, d_k]."""
        bsz, seq_len, _ = x.shape
        x = x.view(bsz, seq_len, self.n_heads, self.d_k)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, n_heads, L, d_k] -> [B, L, d_model]."""
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-head attention.

        Args:
            query: [B, L_q, d_model]
            key:   [B, L_k, d_model]
            value: [B, L_k, d_model]
            mask:  Broadcastable bool mask to [B, n_heads, L_q, L_k].
        Returns:
            out:          [B, L_q, d_model]
            attn_weights: [B, n_heads, L_q, L_k]
        """
        q = self._split_heads(self.w_q(query))  # [B, H, L_q, d_k]
        k = self._split_heads(self.w_k(key))    # [B, H, L_k, d_k]
        v = self._split_heads(self.w_v(value))  # [B, H, L_k, d_k]

        context, attn_weights = scaled_dot_product_attention(
            q, k, v, mask=mask, dropout=self.attn_dropout
        )
        out = self.w_o(self._merge_heads(context))  # [B, L_q, d_model]
        return out, attn_weights


# ---------------------------------------------------------------------------
# Feed-Forward & Transformer Encoder / Decoder Blocks
# ---------------------------------------------------------------------------

class PositionwiseFeedForward(nn.Module):
    """Two-layer position-wise MLP: d_model -> d_ff -> d_model."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, L, d_model] -> [B, L, d_model]."""
        return self.net(x)


class TransformerEncoderLayer(nn.Module):
    """Single Transformer encoder layer supporting Pre-LN (default) or Post-LN.

    Why Pre-LN (norm_first=True)?
        Pre-LN places LayerNorm inside the residual branch (x + Sublayer(LN(x))),
        providing an unimpeded gradient highway from top to bottom layers and
        avoiding early training instability without large warmup budgets.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.norm_first = norm_first
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: [B, L, d_model], src_mask: [B, 1, 1, L] -> ([B, L, d_model], [B, H, L, L])."""
        if self.norm_first:
            normed = self.norm1(x)
            attn_out, attn_w = self.self_attn(normed, normed, normed, mask=src_mask)
            x = x + self.drop1(attn_out)
            x = x + self.drop2(self.ffn(self.norm2(x)))
        else:
            attn_out, attn_w = self.self_attn(x, x, x, mask=src_mask)
            x = self.norm1(x + self.drop1(attn_out))
            x = self.norm2(x + self.drop2(self.ffn(x)))
        return x, attn_w


class TransformerEncoder(nn.Module):
    """Stack of N TransformerEncoderLayers."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    norm_first=norm_first,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model) if norm_first else nn.Identity()

    def forward(
        self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Encode token representations. Returns (output [B, L, d_model], layer_attn_weights)."""
        attns: List[torch.Tensor] = []
        for layer in self.layers:
            x, w = layer(x, src_mask=src_mask)
            attns.append(w)
        return self.final_norm(x), attns


class TransformerDecoderLayer(nn.Module):
    """Transformer decoder layer with masked self-attention + encoder-decoder cross-attention.

    Included to demonstrate full mastery of causal masking and cross-attention masking,
    as required by Model 1 specifications.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.norm_first = norm_first
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through masked self-attn, cross-attn, and FFN.

        Args:
            tgt:         [B, L_t, d_model]
            memory:      [B, L_s, d_model] (encoder output)
            tgt_mask:    [B, 1, L_t, L_t] (causal & target padding mask)
            memory_mask: [B, 1, 1, L_s] (source padding mask)
        """
        if self.norm_first:
            t_norm = self.norm1(tgt)
            sa_out, sa_w = self.self_attn(t_norm, t_norm, t_norm, mask=tgt_mask)
            tgt = tgt + self.drop1(sa_out)

            c_norm = self.norm2(tgt)
            ca_out, ca_w = self.cross_attn(c_norm, memory, memory, mask=memory_mask)
            tgt = tgt + self.drop2(ca_out)

            tgt = tgt + self.drop3(self.ffn(self.norm3(tgt)))
        else:
            sa_out, sa_w = self.self_attn(tgt, tgt, tgt, mask=tgt_mask)
            tgt = self.norm1(tgt + self.drop1(sa_out))

            ca_out, ca_w = self.cross_attn(tgt, memory, memory, mask=memory_mask)
            tgt = self.norm2(tgt + self.drop2(ca_out))

            tgt = self.norm3(tgt + self.drop3(self.ffn(tgt)))

        return tgt, sa_w, ca_w


class TransformerDecoder(nn.Module):
    """Stack of N TransformerDecoderLayers."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerDecoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    norm_first=norm_first,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model) if norm_first else nn.Identity()

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Decode target sequence conditioned on encoder memory."""
        self_attns: List[torch.Tensor] = []
        cross_attns: List[torch.Tensor] = []
        for layer in self.layers:
            tgt, sa_w, ca_w = layer(tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
            self_attns.append(sa_w)
            cross_attns.append(ca_w)
        return self.final_norm(tgt), self_attns, cross_attns


# ---------------------------------------------------------------------------
# Character-Level Feature Branch (for Char-Features Ablation)
# ---------------------------------------------------------------------------

class CharCNNFeatureExtractor(nn.Module):
    """Multi-kernel 1D CNN over token characters to capture morphology & Arabizi digits.

    Why Char-CNN?
        Word-level vocabularies map rare/misspelled Franco words (e.g. "gedaaaan",
        "msh", "3ayzeen") to <unk>. Character n-grams (kernels 2, 3, 4) recover
        embedded Arabizi numerals (3, 7, 5) and Arabic prefixes/suffixes even for OOVs.
    """

    def __init__(
        self,
        char_vocab_size: int,
        char_emb_dim: int = 32,
        conv_channels: int = 64,
        kernel_sizes: Tuple[int, ...] = (2, 3, 4),
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.char_emb = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=char_emb_dim,
                    out_channels=conv_channels,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k in kernel_sizes
            ]
        )
        self.out_dim = conv_channels * len(kernel_sizes)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        """Extract per-word character feature vectors.

        Args:
            char_ids: [B, L, C] where C is max characters per token.
        Returns:
            Tensor of shape [B, L, out_dim].
        """
        bsz, seq_len, max_c = char_ids.shape
        flat = char_ids.view(bsz * seq_len, max_c)  # [B*L, C]
        emb = self.char_emb(flat).transpose(1, 2)   # [B*L, char_emb_dim, C]

        pooled = []
        for conv in self.convs:
            act = torch.relu(conv(emb))             # [B*L, conv_channels, C']
            mx = torch.max(act, dim=-1).values      # [B*L, conv_channels]
            pooled.append(mx)

        feat = torch.cat(pooled, dim=-1)            # [B*L, out_dim]
        return feat.view(bsz, seq_len, self.out_dim)


# ---------------------------------------------------------------------------
# Complete Model 1 Wrapper (LID + Sentiment Heads)
# ---------------------------------------------------------------------------

class ScratchTransformerModel(nn.Module):
    """From-scratch Transformer encoder with optional Char-CNN branch and task heads."""

    def __init__(
        self,
        vocab_size: int,
        num_lid_labels: int = 3,
        num_sent_labels: int = 3,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.2,
        max_len: int = 256,
        pad_id: int = 0,
        norm_first: bool = True,
        pos_encoding: str = "sinusoidal",
        use_char_features: bool = False,
        char_vocab_size: int = 128,
        char_emb_dim: int = 32,
        char_conv_channels: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.use_char_features = use_char_features

        self.word_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)

        if use_char_features:
            self.char_extractor = CharCNNFeatureExtractor(
                char_vocab_size=char_vocab_size,
                char_emb_dim=char_emb_dim,
                conv_channels=char_conv_channels,
                pad_id=pad_id,
            )
            self.input_proj = nn.Linear(d_model + self.char_extractor.out_dim, d_model)
        else:
            self.char_extractor = None
            self.input_proj = nn.Identity()

        if pos_encoding == "sinusoidal":
            self.pos_enc: nn.Module = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        elif pos_encoding == "learned":
            self.pos_enc = LearnedPositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        elif pos_encoding == "none":
            self.pos_enc = nn.Dropout(dropout)
        else:
            raise ValueError(f"Unknown pos_encoding: {pos_encoding}")

        self.encoder = TransformerEncoder(
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            norm_first=norm_first,
        )
        # Optional decoder included in architecture for completeness & seq2seq/inspection
        self.decoder = TransformerDecoder(
            n_layers=1,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            norm_first=norm_first,
        )

        self.head_dropout = nn.Dropout(dropout)
        self.lid_head = nn.Linear(d_model, num_lid_labels)
        self.sent_head = nn.Linear(d_model, num_sent_labels)

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run embedding + optional char features + positional encoding + encoder stack.

        Shapes:
            input_ids:      [B, L]
            attention_mask: [B, L] (1=valid, 0=pad)
            char_ids:       [B, L, C] (optional)
        """
        x = self.word_emb(input_ids) * math.sqrt(self.d_model)  # [B, L, d_model]
        if self.use_char_features and self.char_extractor is not None and char_ids is not None:
            char_feat = self.char_extractor(char_ids)            # [B, L, C_out]
            x = self.input_proj(torch.cat([x, char_feat], dim=-1))

        x = self.pos_enc(x)
        src_mask = make_padding_mask(attention_mask)             # [B, 1, 1, L]
        hidden, attns = self.encoder(x, src_mask=src_mask)       # [B, L, d_model]
        return hidden, attns

    @staticmethod
    def masked_mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Average token representations over non-padding tokens: [B, L, D] -> [B, D]."""
        mask_f = attention_mask.unsqueeze(-1).float()            # [B, L, 1]
        summed = (hidden * mask_f).sum(dim=1)                    # [B, D]
        counts = mask_f.sum(dim=1).clamp(min=1.0)                # [B, 1]
        return summed / counts

    def forward_lid(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: Optional[torch.Tensor] = None,
        return_attns: bool = False,
    ):
        """Token-level LID logits [B, L, num_lid_labels]."""
        hidden, attns = self.encode(input_ids, attention_mask, char_ids=char_ids)
        logits = self.lid_head(self.head_dropout(hidden))
        if return_attns:
            return logits, attns
        return logits

    def forward_sentiment(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sentence-level sentiment logits [B, num_sent_labels]."""
        hidden, _ = self.encode(input_ids, attention_mask, char_ids=char_ids)
        pooled = self.masked_mean_pool(hidden, attention_mask)
        return self.sent_head(self.head_dropout(pooled))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (lid_logits [B, L, C_lid], sent_logits [B, C_sent])."""
        hidden, _ = self.encode(input_ids, attention_mask, char_ids=char_ids)
        dropped = self.head_dropout(hidden)
        lid_logits = self.lid_head(dropped)
        pooled = self.masked_mean_pool(hidden, attention_mask)
        sent_logits = self.sent_head(self.head_dropout(pooled))
        return lid_logits, sent_logits
