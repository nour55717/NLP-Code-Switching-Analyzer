"""Mandatory unit tests for Model 1 (from-scratch Transformer).

Verifies:
1. No forbidden PyTorch Transformer modules are imported or called in scratch_transformer.py.
2. Scaled dot-product attention matches F.scaled_dot_product_attention numerically.
3. Padding mask zeros out pad attention weights.
4. Causal mask strictly zeros future attention weights (j > i) and blocks future leakage.
5. Output shapes for encoder, decoder, Char-CNN, and task heads.
6. Positional encoding breaks permutation equivariance; removing it preserves equivariance.
7. Tiny-batch overfit check (loss -> ~0).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from src.models.scratch_transformer import (
    CharCNNFeatureExtractor,
    MultiHeadAttention,
    ScratchTransformerModel,
    TransformerDecoder,
    make_causal_mask,
    make_padding_mask,
    scaled_dot_product_attention,
)
from src.utils.seed import set_seed


def test_no_forbidden_transformer_primitives():
    import ast

    src_path = Path(__file__).resolve().parents[1] / "src" / "models" / "scratch_transformer.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_attrs = {
        "Transformer",
        "TransformerEncoder",
        "TransformerEncoderLayer",
        "TransformerDecoder",
        "TransformerDecoderLayer",
        "MultiheadAttention",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            raise AssertionError(f"Forbidden PyTorch Transformer attribute used: {node.attr}")
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "scaled_dot_product_attention"
            and isinstance(node.value, ast.Name)
            and node.value.id in {"F", "functional"}
        ):
            raise AssertionError("Forbidden F.scaled_dot_product_attention used in Model 1")


def test_scaled_dot_product_attention_matches_pytorch_reference():
    set_seed(42)
    b, h, l_q, l_k, d_k = 2, 4, 6, 8, 16
    q = torch.randn(b, h, l_q, d_k)
    k = torch.randn(b, h, l_k, d_k)
    v = torch.randn(b, h, l_k, d_k)

    # Unmasked parity
    out_ours, _ = scaled_dot_product_attention(q, k, v)
    out_ref = F.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(out_ours, out_ref, atol=1e-5)

    # Masked parity
    valid = torch.tensor(
        [[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.bool
    )
    mask = make_padding_mask(valid)  # [B, 1, 1, L_k]
    out_ours_m, weights = scaled_dot_product_attention(q, k, v, mask=mask)
    out_ref_m = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(out_ours_m, out_ref_m, atol=1e-5)

    # Zero attention weight on padded key columns
    assert torch.allclose(weights[:, :, :, 5:], torch.zeros_like(weights[:, :, :, 5:]), atol=1e-6)


def test_causal_mask_blocks_future_tokens():
    set_seed(42)
    b, h, l, d_k = 2, 2, 5, 8
    q = torch.randn(b, h, l, d_k)
    k = torch.randn(b, h, l, d_k)
    v = torch.randn(b, h, l, d_k)

    causal = make_causal_mask(l, q.device)
    out1, weights = scaled_dot_product_attention(q, k, v, mask=causal)

    # Upper triangle (j > i) must have zero weight
    upper = torch.triu(torch.ones(l, l, dtype=torch.bool), diagonal=1)
    assert torch.allclose(weights[:, :, upper], torch.zeros_like(weights[:, :, upper]), atol=1e-7)

    # Perturbing future tokens (pos >= 3) must NOT alter outputs at pos <= 2
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 3:, :] += 50.0
    v2[:, :, 3:, :] += 50.0
    out2, _ = scaled_dot_product_attention(q, k2, v2, mask=causal)
    assert torch.allclose(out1[:, :, :3, :], out2[:, :, :3, :], atol=1e-6)


def test_decoder_cross_attention_and_shapes():
    set_seed(42)
    dec = TransformerDecoder(n_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    memory = torch.randn(3, 7, 32)
    tgt = torch.randn(3, 5, 32)
    src_valid = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1],
        ]
    )
    mem_mask = make_padding_mask(src_valid)
    tgt_mask = make_causal_mask(5, tgt.device)

    out, self_attns, cross_attns = dec(tgt, memory, tgt_mask=tgt_mask, memory_mask=mem_mask)
    assert out.shape == (3, 5, 32)
    assert len(self_attns) == 2 and len(cross_attns) == 2
    # Cross-attention weights on padded memory positions must be 0
    assert torch.allclose(cross_attns[0][0, :, :, 5:], torch.zeros(4, 5, 2), atol=1e-6)


def test_model_shapes_and_char_branch():
    set_seed(42)
    mha = MultiHeadAttention(d_model=32, n_heads=4)
    x = torch.randn(2, 6, 32)
    y, w = mha(x, x, x)
    assert y.shape == (2, 6, 32) and w.shape == (2, 4, 6, 6)

    char_ext = CharCNNFeatureExtractor(char_vocab_size=64, char_emb_dim=16, conv_channels=16)
    c_ids = torch.randint(0, 64, (2, 6, 10))
    assert char_ext(c_ids).shape == (2, 6, 48)

    model = ScratchTransformerModel(
        vocab_size=100,
        num_lid_labels=3,
        num_sent_labels=3,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        dropout=0.0,
        use_char_features=True,
        char_vocab_size=64,
    )
    ids = torch.randint(1, 100, (2, 6))
    mask = torch.ones(2, 6, dtype=torch.long)
    lid_logits, sent_logits = model(ids, mask, char_ids=c_ids)
    assert lid_logits.shape == (2, 6, 3)
    assert sent_logits.shape == (2, 3)


def test_positional_encoding_sensitivity():
    set_seed(42)
    ids = torch.tensor([[5, 12, 23, 34]])
    ids_perm = torch.tensor([[34, 23, 12, 5]])
    mask = torch.ones_like(ids)

    model_pos = ScratchTransformerModel(
        vocab_size=50, d_model=32, n_heads=4, n_layers=1, d_ff=64, dropout=0.0, pos_encoding="sinusoidal"
    )
    model_pos.eval()
    l1 = model_pos.forward_lid(ids, mask)
    l2 = model_pos.forward_lid(ids_perm, mask)
    # With positional encoding, reversed token 5 should NOT match original token 5 output
    assert not torch.allclose(l1[:, 0, :], l2[:, 3, :], atol=1e-4)

    model_nopos = ScratchTransformerModel(
        vocab_size=50, d_model=32, n_heads=4, n_layers=1, d_ff=64, dropout=0.0, pos_encoding="none"
    )
    model_nopos.eval()
    n1 = model_nopos.forward_lid(ids, mask)
    n2 = model_nopos.forward_lid(ids_perm, mask)
    # Without positional encoding, self-attention is permutation-equivariant
    assert torch.allclose(n1[:, 0, :], n2[:, 3, :], atol=1e-5)


def test_tiny_batch_overfit():
    set_seed(42)
    model = ScratchTransformerModel(
        vocab_size=60,
        num_lid_labels=3,
        num_sent_labels=3,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.0,
    )
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    ids = torch.randint(1, 60, (4, 8))
    mask = torch.ones(4, 8, dtype=torch.long)
    lid_y = torch.randint(0, 3, (4, 8))
    sent_y = torch.randint(0, 3, (4,))

    final_loss = 10.0
    for _ in range(100):
        opt.zero_grad()
        lid_logits, sent_logits = model(ids, mask)
        loss = F.cross_entropy(lid_logits.view(-1, 3), lid_y.view(-1)) + F.cross_entropy(sent_logits, sent_y)
        loss.backward()
        opt.step()
        final_loss = loss.item()

    assert final_loss < 0.05, f"Expected tiny-batch overfit loss < 0.05, got {final_loss:.4f}"
