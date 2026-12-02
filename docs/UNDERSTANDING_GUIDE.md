# Understanding Guide: Every Component Explained Simply (`docs/UNDERSTANDING_GUIDE.md`)

This guide explains every neural, linguistic, and evaluation building block in our project in plain language, along with exact tensor shapes and likely oral-exam questions.

---

## 1. Scaled Dot-Product Attention
**Simple intuition:** Imagine every token holds a **Query** ("what context am I looking for?"), a **Key** ("what kind of word am I?"), and a **Value** ("what meaning do I pass along if selected?"). Dot products between Queries and Keys measure relevance; `softmax` turns those scores into weights summing to 1; multiplying by Values produces a context-aware vector.

**Shapes (`src/models/scratch_transformer.py`):**
- `Q`: `[B, H, L_q, d_k]`, `K`: `[B, H, L_k, d_k]`, `V`: `[B, H, L_k, d_v]`
- `scores = (Q @ K^T) / sqrt(d_k)` $\rightarrow$ `[B, H, L_q, L_k]`
- `attn_weights = softmax(scores, dim=-1)` $\rightarrow$ `[B, H, L_q, L_k]`
- `output = attn_weights @ V` $\rightarrow$ `[B, H, L_q, d_v]`

**Oral Q&A:**
- *Q: Why divide by $\sqrt{d_k}$?*
  **A:** If entries of $q$ and $k$ have mean 0 and variance 1, their dot product $\sum_{i=1}^{d_k} q_i k_i$ has variance $d_k$. For large $d_k$, dot products become large in magnitude, pushing `softmax` into flat regions with tiny gradients. Dividing by $\sqrt{d_k}$ restores variance to 1.

---

## 2. Multi-Head Attention
**Simple intuition:** One attention head can only focus on one relationship at a time (e.g., an adjective looking at its noun). By projecting `d_model` into $H$ smaller subspaces of size $d_k = d_{\text{model}} / H$, different heads can simultaneously track language-switch boundaries, Arabic clitic attachment (`el` + `movie`), and negation (`msh` + `kwayes`).

**Shapes:**
- Input `x`: `[B, L, d_model]`
- Linear projections (`W_q, W_k, W_v`): `[B, L, d_model]`
- `_split_heads`: `.view(B, L, H, d_k).transpose(1, 2)` $\rightarrow$ `[B, H, L, d_k]`
- `_merge_heads`: `.transpose(1, 2).contiguous().view(B, L, d_model)` $\rightarrow$ `[B, L, d_model]`
- Output projection `W_o`: `[B, L, d_model]`

**Oral Q&A:**
- *Q: Why do we need `contiguous()` before `view()` in `_merge_heads`?*
  **A:** `transpose(1, 2)` changes tensor strides without copying memory, making the tensor non-contiguous. `view()` requires contiguous memory layout, so `.contiguous()` ensures safe reshaping back to `[B, L, d_model]`.

---

## 3. Masking (Padding Mask & Causal Mask)
**Simple intuition:**
- **Padding mask** (`[B, 1, 1, L]`): Sentences in a batch have different lengths and are padded with `<pad>`. Setting pad positions to `-1e9` before `softmax` guarantees 0 attention weight to `<pad>` tokens.
- **Causal mask** (`[1, 1, L, L]`): Used in the Transformer **decoder** during autoregressive generation so token $i$ can only attend to positions $j \le i$ (never peeking into the future $j > i$).
- **Cross-attention mask**: In the decoder's cross-attention layer, queries come from the target sequence (`L_t`) while keys/values come from the encoder's output (`L_s`), so we apply the *source* padding mask `[B, 1, 1, L_s]`.

**Oral Q&A:**
- *Q: Why mask BEFORE `softmax` rather than zeroing AFTER `softmax`?*
  **A:** Zeroing after softmax breaks the probability normalization (weights would no longer sum to 1) and lets padded tokens dilute valid attention weights. Setting masked logits to $-\infty$ (`-1e9`) before softmax forces $\exp(-10^9) \approx 0$ and renormalizes the valid tokens cleanly.

---

## 4. Positional Encoding
**Simple intuition:** Self-attention is a set operation—if you permute the input words without positional encoding, you get the exact same representations in permuted order (verified in `test_positional_encoding_sensitivity`). Adding sinusoidal waves $\sin(\text{pos} / 10000^{2i/d})$ and $\cos(\text{pos} / 10000^{2i/d})$ injects token order without extra learned parameters.

**Oral Q&A:**
- *Q: Why add positional encoding instead of concatenating it?*
  **A:** Concatenation increases `d_model` and parameter count in every projection layer. Because embeddings start near small magnitudes and linear projections in MHA/FFN can read orthogonal subspaces, addition works effectively at zero parameter cost.

---

## 5. LayerNorm, Residual Connections (Pre-LN vs. Post-LN) & FFN
- **Residual connection (`x + sublayer(x)`):** Gives gradients a direct path backward through deep stacks, preventing vanishing gradients.
- **Pre-LN (`x + Sublayer(LN(x))`, our default) vs. Post-LN (`LN(x + Sublayer(x))`):** In Post-LN, LayerNorm sits on the main residual highway, which can cause large gradient norms near the output and instability without long LR warmup. Pre-LN keeps the residual path unscaled, stabilizing training on smaller datasets.
- **Position-wise FFN:** Applies `Linear(d_model -> d_ff) -> GELU -> Dropout -> Linear(d_ff -> d_model)` independently at each token position, adding non-linear feature mixing after attention gathers context.

---

## 6. Tokenizer Behavior (Word+Char vs. XLM-R vs. MARBERTv2 vs. mBERT)
- **Model 1 WordVocab:** Splits on whitespace/punctuation; unknown words become `<unk>`. Franco spelling noise (`gedaaaan`, `3ayzeen`) causes high OOV rates. Adding our **Franco normalizer** maps variants to existing Arabic words, and adding **Char-CNN** captures Arabizi numerals (`3, 7, 5`) even for OOV words.
- **XLM-R (SentencePiece Unigram, 250k vocab):** Handles both Arabic and English well, but shatters unnormalized Franco words into tiny 1–2 character Latin pieces (high subword fertility).
- **MARBERTv2 (WordPiece, 100k vocab, Arabic-tweet pretrained):** Very low fertility on Egyptian Arabic script (e.g., 1–1.2 subwords/word), but breaks English and unnormalized Franco heavily because its vocabulary is Arabic-centric. Normalizing Franco $\rightarrow$ Arabic directly unlocks MARBERTv2's Egyptian representations!
- **mBERT (WordPiece, 110k vocab):** Balanced across 104 languages but smaller Arabic tweet coverage than MARBERTv2 and smaller multilingual capacity than XLM-R.
- **Subword Label Alignment:** When a word splits into `[sub1, sub2, sub3]`, we assign the gold LID label to `sub1` and `-100` (ignored by `CrossEntropyLoss`) to `sub2, sub3` and special tokens (`<s>`, `</s>`). At inference, we read the prediction of `sub1` for each word.

---

## 7. Multitask Loss & Task Sampling (Model 3)
- **Why multitask?** Token-level LID teaches the encoder script/language boundaries (`el` = `AR`, `movie` = `EN`), while sentence-level sentiment teaches semantic polarity. Sharing the encoder reduces total parameters by ~50% compared to two separate Model 2 encoders.
- **Batching:** Since LID (LinCE+BAEC) and Sentiment (ArSAS) come from separate datasets, we use **proportional/alternating task batching**: each step samples a batch from one task, runs the shared encoder + that task's head, scales the loss, and accumulates gradients across tasks before stepping AdamW.
- **Fixed vs. Uncertainty Weighting:** Fixed loss uses $\lambda_{\text{LID}} \mathcal{L}_{\text{LID}} + \lambda_{\text{sent}} \mathcal{L}_{\text{sent}}$. Homoscedastic uncertainty weighting learns $\log \sigma_{\text{task}}^2$ automatically so neither task dominates gradients solely due to loss scale.

---

## 8. CRF-Free Token Tagging
**Simple intuition:** A Linear-Chain CRF models explicit transition scores $T[y_{t-1}, y_t]$ between adjacent tags and runs Viterbi decoding. In Transformers, self-attention already conditions every token representation $h_t$ on the full left and right context simultaneously, so an independent token-level linear softmax head (`nn.Linear(d_model, 3)`) achieves strong tagging accuracy without Viterbi's sequential decoding overhead. (Trade-off: without CRF, tag dependencies are modeled implicitly in hidden states rather than enforced as hard transition constraints.)

---

## 9. Evaluation Metrics
- **Token-level Macro-F1 (LID):** Unweighted mean of F1 across `AR`, `EN`, and `OTHER_NE`. Crucial because `AR` makes up ~79% of LID tokens—plain accuracy would reward ignoring `EN` and `OTHER_NE`.
- **Sentence-level Macro-F1 (Sentiment):** Unweighted mean of F1 across `Negative`, `Neutral`, `Positive` on ArSAS (handles class imbalance where `Positive` is smaller than `Negative`/`Neutral`).
- **Normalizer Metrics:** **Exact Match** (fraction of predicted Arabic strings identical to gold after orthographic normalization) and **Character Error Rate (CER)** = $\sum \text{Levenshtein}(\hat{y}, y) / \sum |y|$.
- **IAA Metrics:** **Cohen's $\kappa$** and **Krippendorff's $\alpha$**, which both correct for chance agreement.
- **Paired Bootstrap Test:** Resamples test examples with replacement 1,000 times to compute a 95% confidence interval and $p$-value for the difference in macro-F1 between two models.
