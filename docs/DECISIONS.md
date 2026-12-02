# Architectural & Dataset Decisions (`docs/DECISIONS.md`)

This document logs every major engineering and research decision made during the project, together with empirical justification and trade-offs.

---

## 1. Downstream Task: Sentiment Analysis vs. Toxicity Detection
**Decision:** Choose **3-class Sentiment Analysis (`Negative`, `Neutral`, `Positive`)** as the downstream task.

**Justification:**
1. **Public data availability & Egyptian dialect coverage:** Both `arbml/ArSAS` (19,897 tweets spanning MSA and Egyptian/regional dialects) and `arbml/ASTD` (9,694 Egyptian Arabic tweets) are publicly downloadable, well-studied benchmarks with clear label schemas. By contrast, public Arabic toxicity datasets are either smaller, MSA-heavy, or lack balanced multi-class dialectal coverage.
2. **Alignment with social-media code-switching:** Mixed Egyptian–Franco–English posts (e.g., *"el movie كانت gamda gedan"*) naturally express sentiment through elongation (*"gedaaaan"*), emojis, and English/Franco evaluative adjectives (*"gamda"*, *"boring"*), making sentiment an ideal testbed for task-aware preprocessing and normalization ablations.
3. **Label mapping on ArSAS:** ArSAS contains four labels (`Negative`, `Neutral`, `Positive`, `Mixed`). We evaluate 3-class sentiment (`Negative`, `Neutral`, `Positive`), excluding `Mixed` (or reporting it transparently in EDA) because `Mixed` represents a small, highly ambiguous minority class whose exclusion is standard in Arabic sentiment benchmarks, and we address remaining class imbalance via class-weighted cross-entropy loss.

---

## 2. LID Dataset Fallback & Multi-Source Coverage
**Decision:** Use **`CodeMixBench/CodeMixBench` (`lid/lid_msaea.csv`)** + **`TaghreedT/BAEC` (`AEC.xml`)** as our verified LID datasets, supplemented by our **self-annotated Arabic–Franco–English OOD evaluation set** (`data/self_annotated/`).

**Justification (verified during Phase 0):**
1. The official LinCE download endpoint (`https://ritual.uh.edu/lince/libaccess/.../lid_msaea.zip`, referenced by `lince-benchmark/lince`) timed out (`ConnectTimeoutError`) during Phase 0 verification.
2. `CodeMixBench/CodeMixBench` (Apache-2.0) provides the verified LinCE `lid_msaea` validation split (1,116 sentences, 21,982 tokens) with `lang1` (MSA), `lang2` (Egyptian Arabic), `ne`, `other`, `ambiguous`, and `mixed`, plus `lid_hineng` (744 sentences) and `lid_spaeng` (3,332 sentences) for the zero-shot transfer bonus (B3).
3. Because `lid_msaea` distinguishes **MSA vs. Egyptian Arabic** (mostly Arabic script) rather than **Arabic vs. English**, we incorporate `TaghreedT/BAEC` (Bangor Arabic–English Code-Switching corpus, 45,251 words, manually annotated Facebook posts covering MSA/Egyptian/Saudi + English).
4. **Unified LID Tagset (`AR`, `EN`, `OTHER_NE`):**
   - For Option 1's cross-lingual specification (*Arabic / English / other-or-named-entity*), we map:
     - `lid_msaea`: `lang1` (MSA) and `lang2` (EA) $\rightarrow$ `AR`; `ne`, `other`, `ambiguous`, `mixed` $\rightarrow$ `OTHER_NE` (while retaining original `lang1`/`lang2` metadata for the Phase 7 dialect breakdown).
     - `BAEC`: `<MSA>`, `<Egyptian>`, `<Saudi>`, `<Hadith>`, `<Dialect>` $\rightarrow$ `AR`; `<English>` $\rightarrow$ `EN`; `<no.E>`, `<no.A>`, `<PostCode>`, punctuation/symbols $\rightarrow$ `OTHER_NE`.
     - Self-annotated sample: Arabic-script & Franco/Arabizi tokens $\rightarrow$ `AR` (with sub-tag `FRANCO` preserved in metadata for script error analysis & normalization), English $\rightarrow$ `EN`, NE/punctuation/mentions/emojis $\rightarrow$ `OTHER_NE`.
   - Zero-shot B3 (`lid_hineng`, `lid_spaeng`): uses a 3-way structural tag mapping (`L1/Matrix` $\rightarrow$ `LANG_A`, `L2/Embedded` $\rightarrow$ `LANG_B`, `ne/other/mixed/ambiguous/unk/fw` $\rightarrow$ `OTHER_NE`) so a model trained on Arabic–English (`AR`/`EN`/`OTHER_NE`) can be evaluated zero-shot on Hindi–English and Spanish–English.

---

## 3. Model 1 (From-Scratch Transformer) Architecture Choices
- **Pre-LN vs. Post-LN:** Default to **Pre-LN** (`LayerNorm` before Attention and FFN sub-layers) because Pre-LN stabilizes gradients without requiring delicate learning-rate warmup on small/medium datasets; **Post-LN** is retained as a configurable ablation (`norm_first: false`).
- **Positional Encoding:** Sinusoidal positional encoding by default (zero extra learned parameters, extrapolates cleanly to longer test sequences), with learned positional embeddings supported via config.
- **Decoder & Causal Masking:** Implemented in full (`TransformerDecoderLayer`, `TransformerDecoder`, causal upper-triangular mask, and cross-attention padding mask) and verified by unit tests (`tests/test_scratch_transformer.py`), even though sequence tagging and classification use the encoder stack.

---

## 4. Model 2 & Model 3 Encoder Selection
- **Primary Multilingual Encoder:** `xlm-roberta-base` (SentencePiece Unigram tokenizer over 100 languages; strong Latin/English + Arabic script + transliterated token coverage).
- **Comparison Backbones:** `UBC-NLP/MARBERTv2` (pretrained specifically on 1B Arabic tweets including Egyptian dialect) and `bert-base-multilingual-cased` (mBERT, WordPiece).
- **Memory Optimization for 4 GB GPU:** Use `fp16` mixed precision, `max_length=128`, micro-batch size 8 with gradient accumulation steps = 2 (effective batch size 16), gradient clipping at `1.0`, and freeze the static subword embedding lookup table (`encoder.embeddings`) on `<= 6 GB` GPUs so all 12 Transformer encoder layers + task heads remain fully trainable within ~2.4 GB peak VRAM (instead of hitting >4 GB AdamW optimizer state overhead on `xlm-roberta-base`'s 250k vocabulary).
